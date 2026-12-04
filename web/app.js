const $ = (id) => document.getElementById(id);
const preview = $("preview");
const uploadCanvas = document.createElement("canvas");
const uploadContext = uploadCanvas.getContext("2d");
const overlay = $("overlay");
const overlayContext = overlay.getContext("2d");

const state = {
  stream: null,
  busy: false,
  frameErrors: 0,
  lastFrameAt: 0,
  cameraSession: 0,
  frameRequest: null,
  lastRenderedFrameAt: 0,
  recognition: null,
  recognitionTimer: null,
  recognitionRetry: 0,
  recognitionBlocked: false,
  voiceBusy: false,
  voiceTask: "idle",
  voiceSequence: 0,
  speechAudio: null,
  cancelSpeech: null,
  mediaAudio: null,
  searchTarget: "",
  lastGuidance: "",
  activeSearchId: null,
  pendingSearch: null,
  completedSearchId: null,
  lastSpoken: "",
  lastSpokenAt: 0,
  newsPlaybackSequence: 0,
  weatherLocation: null,
  lastResult: null,
  careProfile: { caregiver: {}, patient: {} },
  medications: [],
};

function normalizeSearchLabel(value) {
  return String(value || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "")
    .toLocaleLowerCase("vi").replace(/đ/g, "d").trim();
}

const TAB_LABELS = { overview: "Tổng quan", care: "Chăm sóc & y tế", camera: "Camera AI", logs: "Nhật ký" };

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  const rawBody = await response.text();
  let body;
  try {
    body = rawBody ? JSON.parse(rawBody) : {};
  } catch {
    const detail = rawBody.trim().startsWith("Internal Server Error")
      ? "Máy chủ gặp lỗi nội bộ. Xem terminal chạy EchoCare để biết nguyên nhân."
      : `Máy chủ trả phản hồi không hợp lệ (HTTP ${response.status}).`;
    throw new Error(detail);
  }
  if (!response.ok) {
    const error = new Error(body.detail || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return body;
}

function setConnection(status, label) {
  const element = $("connection");
  element.classList.toggle("connected", status === "connected");
  element.classList.toggle("disconnected", status === "disconnected");
  element.querySelector("span:last-child").textContent = label;
}

function formatTime(value, withDate = false) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleTimeString("vi-VN", withDate ? { hour: "2-digit", minute: "2-digit", second: "2-digit" } : { hour: "2-digit", minute: "2-digit" });
}

function renderSnapshot(snapshot) {
  const status = snapshot.status || {};
  const cameraOn = status.camera === "running";

  $("topModelStatus").textContent = cameraOn ? "Camera đang bật" : "Đang kết nối";
  $("navCameraDot").classList.toggle("on", cameraOn);
  $("cameraLiveBadge").classList.toggle("on", cameraOn);
  $("cameraLiveBadge").querySelector("span").textContent = cameraOn ? "CAMERA LIVE" : "CAMERA OFF";
  $("stageStatus").textContent = cameraOn ? "Đang nhận frame" : "Đang chờ camera";
  $("videoPlaceholder").classList.toggle("hidden", cameraOn);
  updateCameraButtons(cameraOn);

  if (!state.stream && snapshot.latest_frame) renderResult(snapshot.latest_frame, false);
  if (snapshot.search) renderSearch(snapshot.search, false);
}

function drawOverlay(result) {
  state.lastResult = result;
  const rect = overlay.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  overlay.width = Math.max(1, Math.round(rect.width * ratio));
  overlay.height = Math.max(1, Math.round(rect.height * ratio));
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  if (!result?.frame_size) return;

  const frameWidth = result.frame_size.width;
  const frameHeight = result.frame_size.height;
  const scale = Math.min(overlay.width / frameWidth, overlay.height / frameHeight);
  const offsetX = (overlay.width - frameWidth * scale) / 2;
  const offsetY = (overlay.height - frameHeight * scale) / 2;
  overlayContext.font = `${Math.max(12, 13 * ratio)}px "DM Sans", sans-serif`;

  for (const detection of result.detections || []) {
    const [x1, y1, x2, y2] = detection.bbox;
    const x = offsetX + x1 * scale;
    const y = offsetY + y1 * scale;
    const width = (x2 - x1) * scale;
    const height = (y2 - y1) * scale;
    const query = normalizeSearchLabel(state.searchTarget);
    const labels = [normalizeSearchLabel(detection.label), normalizeSearchLabel(detection.label_vi)];
    const isPinned = query && labels.some((label) => label === query || label.includes(query) || query.includes(label));
    const color = detection.proximity?.level === "critical" ? "#f07878"
      : detection.proximity?.level === "warning" ? "#eabe74" : isPinned ? "#9c8cff"
        : detection.confirmed ? "#69d7ae" : "#eabe74";
    overlayContext.strokeStyle = color;
    overlayContext.lineWidth = isPinned ? 3 * ratio : 2 * ratio;
    overlayContext.strokeRect(x, y, width, height);
    const label = `${detection.label_vi || detection.label} ${Math.round(detection.confidence * 100)}%`;
    const labelWidth = overlayContext.measureText(label).width + 12 * ratio;
    const labelY = Math.max(offsetY, y - 23 * ratio);
    overlayContext.fillStyle = color;
    overlayContext.fillRect(x, labelY, labelWidth, 21 * ratio);
    overlayContext.fillStyle = "#000000";
    overlayContext.fillText(label, x + 6 * ratio, labelY + 15 * ratio);
  }
}

const walkingMessages = {
  left: "Vùng bên trái có ít dấu hiệu vật cản hơn. Hãy kiểm tra rồi xoay nhẹ sang trái.",
  right: "Vùng bên phải có ít dấu hiệu vật cản hơn. Hãy kiểm tra rồi xoay nhẹ sang phải.",
  continue: "Camera chưa thấy vật cản trên hướng này. Có thể tiếp tục chậm.",
};
let walkingVoice = null;
let lastWalking = {session: -1, direction: null, at: 0};
let walkingScanSince = null;
let walkingClearSince = null;

function cancelWalkingVoice() {
  if (!walkingVoice) return;
  walkingVoice = null;
  stopVoicePlayback("Đang xác nhận lại hướng nhìn.");
}

function announceWalking(result) {
  const direction = result.walking?.state;
  const now = Date.now();
  if (lastWalking.session !== state.cameraSession) {
    lastWalking = {session: state.cameraSession, direction: null, at: 0};
    walkingScanSince = null;
    walkingClearSince = null;
  }
  if (result.obstacles?.state === "clear" && walkingMessages[lastWalking.direction] &&
      lastWalking.direction !== "continue") {
    walkingClearSince ??= now;
    if (now - walkingClearSince >= 2000) lastWalking.direction = null;
  } else {
    walkingClearSince = null;
  }
  if (direction === "scanning") {
    walkingScanSince ??= now;
    if (now - walkingScanSince >= 1000) lastWalking.direction = null;
  } else {
    walkingScanSince = null;
    if (direction === "continue" && result.walking.fresh && lastWalking.direction !== "continue") {
      lastWalking.direction = null;
    }
  }
  if (walkingVoice && (walkingVoice.direction !== direction || result.obstacles?.alert)) {
    cancelWalkingVoice();
  }
  if (result.obstacles?.alert) {
    lastWalking.at = now;
    announceObstacleAlert(result.obstacles.alert);
    return;
  }
  if (!result.walking?.fresh || !walkingMessages[direction] || state.voiceBusy ||
      result.obstacles?.state === "critical") return;
  if (lastWalking.direction === direction || now - lastWalking.at < 4000) return;
  const playback = {direction};
  walkingVoice = playback;
  $("guidance").textContent = walkingMessages[direction];
  void playSpeech(walkingMessages[direction], () => {
    if (walkingVoice === playback) {
      lastWalking.direction = direction;
      lastWalking.at = Date.now();
    }
  }).finally(() => {
    if (walkingVoice === playback) walkingVoice = null;
  });
}

function renderResult(result, announce = true) {
  if (!result) return false;
  const capturedAt = Date.parse(result.timestamp);
  if (!Number.isFinite(capturedAt) || capturedAt <= state.lastRenderedFrameAt) return false;
  state.lastRenderedFrameAt = capturedAt;
  state.lastFrameAt = Date.now();
  $("stageStatus").textContent = "Đang nhận diện";
  state.lastResult = result;
  requestAnimationFrame(() => {
    if (state.lastResult === result) drawOverlay(result);
  });
  if (announce && state.stream) announceWalking(result);
  return true;
}

function speak(text, urgent = false) {
  if (!text || !("speechSynthesis" in window) || state.voiceBusy) return;
  const now = Date.now();
  if (text === state.lastSpoken && now - state.lastSpokenAt < 4500) return;
  state.lastSpoken = text;
  state.lastSpokenAt = now;
  if (urgent) window.speechSynthesis.cancel();
  speakVietnamese(text);
}

function announceObstacleAlert(alert) {
  if (!state.stream || !alert?.message || alert.level !== "critical") return;
  if (state.voiceBusy) stopVoicePlayback("Đang ưu tiên cảnh báo vật cản.", false);
  clearTimeout(state.recognitionTimer);
  state.recognitionTimer = null;
  try { state.recognition?.stop(); } catch {}
  // Obstacle alerts use the app's Vietnamese neural TTS stream, not the
  // operating system's optional installed vi-VN speech voice.
  void playSpeech(alert.message);
}

function setCameraFeedStale() {
  if (!state.stream || !state.lastFrameAt || Date.now() - state.lastFrameAt < 4000) return;
  cancelWalkingVoice();
  state.lastFrameAt = 0;
  state.lastResult = null;
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  $("stageStatus").textContent = "Camera chưa có kết quả mới";
  $("guidance").textContent = "Không có frame mới để kiểm tra vật cản. Dừng lại và quan sát trực tiếp.";
  if (state.searchTarget) {
    $("searchStatus").textContent = "Camera chưa cập nhật; tạm dừng hướng dẫn tìm kiếm.";
    $("searchStatusDot").className = "status-mini-dot error";
  }
}

function speakVietnamese(text, onend = null, onstart = null, onerror = onend) {
  if (!text || !("speechSynthesis" in window)) return false;
  const voices = window.speechSynthesis.getVoices();
  const voice = voices.find((item) => /^vi(?:-|$)/i.test(item.lang))
    || voices.find((item) => /vietnam|hoai my|nam minh/i.test(item.name));
  if (!voice) {
    setVoiceStatus("Thiết bị chưa có giọng đọc tiếng Việt. Hãy cài voice tiếng Việt trong cài đặt hệ điều hành.", "error");
    return false;
  }
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.voice = voice;
  utterance.lang = "vi-VN";
  utterance.onend = onend;
  utterance.onstart = onstart;
  utterance.onerror = onerror;
  window.speechSynthesis.speak(utterance);
  return true;
}

function setVoiceStatus(text, task = state.voiceTask) {
  state.voiceTask = task;
  $("searchStatus").textContent = text;
  $("speechWave").hidden = !["tts", "music"].includes(task);
}

function stopVoicePlayback(message = "Đã dừng phát.", resumeMic = true) {
  state.voiceSequence += 1;
  state.newsPlaybackSequence += 1;
  state.cancelSpeech?.();
  window.speechSynthesis?.cancel();
  for (const player of [state.speechAudio, state.mediaAudio]) {
    if (!player) continue;
    player.pause();
    player.removeAttribute("src");
    player.load();
  }
  state.speechAudio = null;
  state.mediaAudio = null;
  state.voiceBusy = false;
  setVoiceStatus(message, "idle");
  if (resumeMic) startVoiceRecognition();
}

function splitSpeechText(text, limit = 1000) {
  const parts = [];
  let remaining = text.trim();
  while (remaining.length > limit) {
    const candidate = remaining.slice(0, limit + 1);
    let cut = Math.max(candidate.lastIndexOf(". "), candidate.lastIndexOf("! "), candidate.lastIndexOf("? "));
    cut = cut >= limit / 2 ? cut + 1 : candidate.lastIndexOf(" ");
    if (cut < 1) cut = limit;
    parts.push(remaining.slice(0, cut).trim());
    remaining = remaining.slice(cut).trim();
  }
  if (remaining) parts.push(remaining);
  return parts;
}

async function playSpeech(text, onPlaying, onEnded, resumeMic = true) {
  if (!text) return false;
  const sequence = state.voiceSequence;
  const chunks = splitSpeechText(text);
  for (let i = 0; i < chunks.length; i++) {
    if (sequence !== state.voiceSequence) return false;
    const success = await playSpeechChunk(chunks[i], i === 0 ? onPlaying : null, null, false);
    if (!success || sequence !== state.voiceSequence) {
      if (resumeMic && sequence === state.voiceSequence) startVoiceRecognition();
      return false;
    }
  }
  onEnded?.();
  if (resumeMic && sequence === state.voiceSequence) {
    state.voiceBusy = false;
    setVoiceStatus("Mic sẵn sàng.", "idle");
    startVoiceRecognition();
  }
  return true;
}

function playSpeechChunk(text, onPlaying, onEnded, resumeMic) {
  // Dùng chung cho bản tin, lời nhắc và hướng dẫn camera. Kết quả true chỉ báo một lượt phát đã kết thúc.
  if (!text) return Promise.resolve(false);
  state.voiceBusy = true;
  setVoiceStatus("Đang chuẩn bị giọng đọc…", "working");
  const sequence = state.voiceSequence;
  return new Promise((resolve) => {
    const audio = new Audio(`/api/exp/tts?voice=female&text=${encodeURIComponent(text)}`);
    state.speechAudio = audio;
    let settled = false;
    let fallbackStarted = false;
    let playing = false;
    let startDeadline;
    let playbackDeadline;
    const finish = (success = false, cancelled = false) => {
      if (settled) return;
      settled = true;
      clearTimeout(startDeadline);
      clearTimeout(playbackDeadline);
      state.cancelSpeech = null;
      if (cancelled || sequence !== state.voiceSequence) return resolve(false);
      if (!success) {
        state.voiceBusy = false;
        state.speechAudio = null;
        setVoiceStatus("Không phát được giọng đọc. Kiểm tra kết nối rồi thử lại.", "error");
        resolve(false);
        if (resumeMic) startVoiceRecognition();
        return;
      }
      state.voiceBusy = !resumeMic;
      state.speechAudio = null;
      if (resumeMic) setVoiceStatus("Mic sẵn sàng.", "idle");
      resolve(true);
      if (resumeMic) startVoiceRecognition();
    };
    state.cancelSpeech = () => finish(false, true);
    const started = () => {
      // Sự kiện phát chỉ phản ánh trạng thái trình duyệt, không xác nhận loa có tiếng.
      if (settled || sequence !== state.voiceSequence) return;
      clearTimeout(startDeadline);
      setVoiceStatus("Đang đọc nội dung.", "tts");
      if (!playing) {
        playing = true;
        onPlaying?.();
      }
    };
    const completed = () => {
      if (settled || sequence !== state.voiceSequence) return;
      if (playing) onEnded?.();
      finish(playing);
    };
    const fallback = () => {
      // Bỏ stream MP3 trước khi chuyển sang giọng tiếng Việt do trình duyệt cung cấp.
      if (settled || fallbackStarted || sequence !== state.voiceSequence) return;
      fallbackStarted = true;
      clearTimeout(startDeadline);
      if (state.speechAudio === audio) setVoiceStatus("TTS đang chậm, thử giọng đọc dự phòng…", "working");
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      state.speechAudio = null;
      startDeadline = setTimeout(() => {
        finish();
        window.speechSynthesis?.cancel();
      }, 5000);
      if (!speakVietnamese(text, completed, started, () => {
        setVoiceStatus("Phát giọng đọc thất bại. Hãy kiểm tra kết nối Internet hoặc voice tiếng Việt.", "error");
        finish();
      })) {
        finish();
      }
    };
    audio.addEventListener("playing", () => {
      if (!fallbackStarted) started();
    });
    audio.addEventListener("waiting", () => {
      if (settled || fallbackStarted || !playing) return;
      setVoiceStatus("Đang tải tiếp giọng đọc…", "working");
      clearTimeout(startDeadline);
      startDeadline = setTimeout(fallback, 4000);
    });
    audio.addEventListener("ended", () => {
      if (!fallbackStarted) completed();
    }, { once: true });
    audio.addEventListener("error", fallback, { once: true });
    startDeadline = setTimeout(fallback, 8000);
    playbackDeadline = setTimeout(() => {
      audio.pause();
      window.speechSynthesis?.cancel();
      finish();
    }, Math.max(30000, text.length * 160));
    audio.play().catch(fallback);
  });
}

function acknowledgePlayback(token) {
  if (token) void api("/api/v1/voice/playback", {
    method: "POST", body: JSON.stringify({token}),
  }).catch(console.warn);
}

async function playMedia(track, sequence, token) {
  if (sequence !== state.voiceSequence) return;
  const audio = new Audio(track.stream_url);
  state.mediaAudio = audio;
  state.voiceBusy = true;
  audio.addEventListener("playing", () => {
    if (sequence === state.voiceSequence) acknowledgePlayback(token);
  }, { once: true });
  setVoiceStatus(`Đang phát ${track.title || "âm thanh"}. Nhấn Escape để dừng.`, "music");
  audio.addEventListener("ended", () => {
    if (sequence !== state.voiceSequence) return;
    state.mediaAudio = null;
    state.voiceBusy = false;
    setVoiceStatus("Đã phát xong.", "idle");
    startVoiceRecognition();
  }, { once: true });
  audio.addEventListener("error", () => {
    if (sequence !== state.voiceSequence) return;
    state.speechAudio = null;
    state.mediaAudio = null;
    state.voiceBusy = false;
    setVoiceStatus("Không phát được nguồn âm thanh.", "error");
    speak("Không phát được nguồn âm thanh.");
    startVoiceRecognition();
  }, { once: true });
  try {
    await audio.play();
  } catch {
    if (sequence !== state.voiceSequence) return;
    state.mediaAudio = null;
    state.voiceBusy = false;
    setVoiceStatus("Trình duyệt từ chối phát âm thanh.", "error");
    speak("Trình duyệt từ chối phát âm thanh.");
    startVoiceRecognition();
  }
}

let reminderDraft = null;
let checkingReminders = false;

async function refreshReminders() {
  const list = $("habitReminders");
  try {
    const { items } = await api("/api/v1/care/reminders");
    const labels = {
      pending: "Đang chờ", delivered: "Đã bắt đầu phát, chưa xác nhận",
      done: "Đã xác nhận xong", snoozed: "Đã hoãn", cancelled: "Đã hủy",
    };
    const rows = items.map((item) => {
      const row = document.createElement("li");
      const when = new Date(item.due_at * 1000).toLocaleString("vi-VN", {
        timeZone: "Asia/Ho_Chi_Minh", dateStyle: "short", timeStyle: "short",
      });
      const status = item.status === "pending" && item.due_at * 1000 < Date.now()
        ? "Đến hạn, chưa ghi nhận phát" : labels[item.status];
      row.className = "reminder-item";
      const identity = document.createElement("div");
      identity.className = "reminder-identity";
      const title = document.createElement("strong");
      title.textContent = item.title;
      const id = document.createElement("span");
      id.textContent = `Số ${item.id}${item.daily ? " · Hằng ngày" : ""}`;
      identity.append(title, id);
      const time = document.createElement("time");
      time.className = "reminder-time";
      time.dateTime = new Date(item.due_at * 1000).toISOString();
      time.textContent = when;
      const badge = document.createElement("span");
      badge.className = `reminder-status reminder-status--${item.status === "pending" && item.due_at * 1000 < Date.now() ? "overdue" : item.status}`;
      badge.textContent = status;
      row.append(identity, time, badge);
      return row;
    });
    if (!rows.length) {
      const empty = document.createElement("li");
      empty.textContent = "Chưa có lịch nhắc.";
      rows.push(empty);
    }
    list.replaceChildren(...rows);
  } catch (error) {
    const row = document.createElement("li");
    row.textContent = error.status === 404
      ? "Máy chủ đang chạy chưa có API lịch nhắc. Hãy khởi động lại EchoCare từ mã mới."
      : `Chưa tải được lịch nhắc: ${error.message}`;
    list.replaceChildren(row);
  }
}

async function checkHabitReminders() {
  if (checkingReminders || state.voiceBusy || document.hidden) return;
  checkingReminders = true;
  const sequence = state.voiceSequence;
  try {
    const { item } = await api("/api/v1/care/reminders/claim", { method: "POST" });
    if (!item || state.voiceBusy || sequence !== state.voiceSequence) return;
    try { state.recognition?.abort(); } catch { /* Mic already idle. */ }
    void playSpeech(`Đến giờ: ${item.title}. Sau lời nhắc, hãy nói xong hoặc hoãn.`, () => {
      api(`/api/v1/care/reminders/${item.id}/playing?lease=${item.claimed_until}`, { method: "POST" })
        .then(refreshReminders)
        .catch(() => { /* Retry after the lease expires. */ });
    });
  } catch {
    // The next poll retries when the service is available.
  } finally {
    checkingReminders = false;
  }
}

async function dispatchVoiceCommand(text) {
  // Gửi câu mic nhận được cho backend phân loại. Lệnh mới vô hiệu hóa lượt phát cũ.
  const draft = reminderDraft;
  reminderDraft = null;
  const answer = normalizeSearchLabel(text).replace(/[.!?,]+$/g, "").trim();
  const activeDraft = draft && Date.now() < draft.expires ? draft : null;
  const confirmReminder = activeDraft?.step === "confirm" && /^(xac nhan|dong y)$/.test(answer);
  if (draft && /^(khong|huy dat lich)$/.test(answer)) {
    await playSpeech("Đã bỏ yêu cầu đặt lịch.");
    return;
  }
  if (confirmReminder) text = activeDraft.text;
  if (activeDraft?.step === "period" && /^(sang|chieu|toi)$/.test(answer)) {
    const period = { sang: "sáng", chieu: "chiều", toi: "tối" }[answer];
    const clean = activeDraft.text.replace(/[.!?,]+$/g, "").trim();
    const recurring = clean.match(/\s+(?:mỗi|hằng|hàng)\s+ngày$/i);
    text = recurring ? clean.slice(0, recurring.index) + " " + period + recurring[0] : clean + " " + period;
  }
  const sequence = ++state.voiceSequence;
  state.cancelSpeech?.();
  window.speechSynthesis?.cancel();
  for (const player of [state.speechAudio, state.mediaAudio]) {
    if (!player) continue;
    player.pause();
    player.removeAttribute("src");
    player.load();
  }
  state.speechAudio = null;
  state.mediaAudio = null;
  state.voiceBusy = true;
  setVoiceStatus("Đang xử lý lệnh.", "working");
  try {
    const result = await api("/api/v1/voice/command", { method: "POST", body: JSON.stringify({ text, confirm_reminder: Boolean(confirmReminder) }) });
    if (sequence !== state.voiceSequence) return;
    if (result.intent === "emergency") {
      state.searchTarget = "";
      state.lastGuidance = "";
      $("guidance").textContent = result.speech_text;
    }
    if (result.intent === "reminder") {
      state.searchTarget = "";
      state.lastGuidance = "";
      $("guidance").textContent = result.speech_text;
      if (result.confirm_reminder || result.clarify_period) {
        reminderDraft = { text, step: result.clarify_period ? "period" : "confirm", expires: Date.now() + 60000 };
      }
      void refreshReminders();
    }
    if (result.intent === "stop_media" || result.reset) {
      stopVoicePlayback("Đã dừng theo yêu cầu.");
      state.searchTarget = "";
      return;
    }
    if (result.intent === "find_object") {
      const search = result.search;
      if (search) renderSearch(search, false);
      if (!state.stream) await startCamera();
      if (sequence !== state.voiceSequence) return;
      await playSpeech(result.speech_text || `Đang tìm ${search?.target || text}.`);
      if (sequence === state.voiceSequence && state.pendingSearch) renderSearch(state.pendingSearch);
      return;
    }
    if ((result.intent === "read_news" || result.intent === "next_news") && result.article) {
      // Khối này chỉ cập nhật dòng mô tả. Hàng đợi bên dưới cũng cập nhật tiêu đề từng tin.
      $("guidance").textContent = `Đang đọc: ${result.article.title || "tin mới"}. Các tin sẽ tự phát lần lượt.`;
    }
    if (result.intent === "read_full_article" && result.article) {
      $("guidance").textContent = result.article.truncated
        ? "Bài báo được rút gọn; đang đọc phần nội dung trích xuất."
        : `Đang đọc bài: ${result.article.title || "bài báo"}.`;
    }
    if (result.track) {
      state.voiceTask = "music";
      setVoiceStatus("Đang chuẩn bị phát âm thanh.", "music");
      await playSpeech(result.speech_text);
      if (sequence !== state.voiceSequence) return;
      await playMedia(result.track, sequence, result.playback_token);
      return;
    }
    if ((result.intent === "read_news" || result.intent === "next_news") && result.article) {
      const newsSequence = ++state.newsPlaybackSequence;
      await playNewsQueue(result, newsSequence);
      return;
    }
    if (result.speech_text && !await playSpeech(result.speech_text, undefined,
      () => acknowledgePlayback(result.playback_token))) return;
    if (sequence === state.voiceSequence) {
      state.voiceBusy = false;
      setVoiceStatus(result.speech_text || "Đã xử lý xong.", "idle");
    }
  } catch (error) {
    if (sequence === state.voiceSequence) {
      state.voiceBusy = false;
      setVoiceStatus(error.message, "error");
      speak(error.message);
    }
  }
}

async function playNewsQueue(firstResult, newsSequence) {
  // Dừng vòng đọc khi có lệnh mới hoặc người dùng hủy. Kiểm tra lại sau mỗi lần chờ mạng.
  let current = firstResult;
  const sequence = state.voiceSequence;
  const active = () => sequence === state.voiceSequence && newsSequence === state.newsPlaybackSequence;
  while (current?.article && active()) {
    $("guidance").textContent = current.article.title || "Tin mới";
    const spoken = await playSpeech(current.speech_text || current.article.tts_text, undefined, undefined, false);
    if (!spoken || !active()) {
      if (active()) startVoiceRecognition();
      return;
    }
    try {
      if (current.playback_token) {
        // Đợi backend ghi nhận tin đã phát trước khi xin tin kế tiếp để tránh nhận lại cùng bài.
        await api("/api/v1/voice/playback", {
          method: "POST", body: JSON.stringify({token: current.playback_token}),
        });
      }
      if (!active()) return;
      current = await api("/api/v1/voice/command", {
        method: "POST", body: JSON.stringify({text: "tin tiếp theo"}),
      });
    } catch (error) {
      if (active()) {
        state.voiceBusy = false;
        setVoiceStatus(`Không chuyển được sang tin kế tiếp: ${error.message}`, "error");
        startVoiceRecognition();
      }
      return;
    }
  }
  if (active() && current?.speech_text) {
    await playSpeech(current.speech_text);
  } else if (active()) {
    state.voiceBusy = false;
    startVoiceRecognition();
  }
}

async function loadFullArticle(url) {
  // Đường gọi bài theo URL. Luồng mic hiện dùng intent read_full_article qua API lệnh.
  try {
    const article = await api(`/api/v1/news/article?url=${encodeURIComponent(url)}`);
    await playSpeech(article.tts_text || "Không tìm thấy nội dung bài báo.");
  } catch (error) {
    setVoiceStatus(error.message, "error");
    speak(error.message);
  }
}

function renderSearch(search, speakGuidance = true) {
  if (!search || search.search_id === state.completedSearchId) return;
  state.activeSearchId = search.search_id;
  state.pendingSearch = search;
  state.searchTarget = search.target || "";
  const status = `Đang tìm: ${search.target}`;
  if (!state.voiceBusy && ($("searchStatus").textContent !== status || state.voiceTask !== "search")) setVoiceStatus(status, state.voiceBusy ? state.voiceTask : "search");
  $("searchStatusDot").className = "status-mini-dot active";
  if (!search.guidance) return;
  const guidance = search.guidance;
  const message = guidance.message || guidance.state || "";
  if ($("guidance").textContent !== message) $("guidance").textContent = message;
  if (speakGuidance && !state.voiceBusy && guidance.state === "found" && guidance.message) {
    state.completedSearchId = search.search_id;
    state.pendingSearch = null;
    state.searchTarget = "";
    state.lastGuidance = guidance.message;
    void completeFoundSearch(search, guidance.message);
  }
  if (guidance.state === "found") $("searchStatusDot").className = "status-mini-dot found";
}

async function completeFoundSearch(search, message) {
  const sequence = state.voiceSequence;
  state.voiceBusy = true;
  setVoiceStatus(`Đã tìm thấy: ${search.target}`, "working");
  try {
    const result = await api(`/api/v1/voice/cancel?search_id=${encodeURIComponent(search.search_id)}`, {method: "POST"});
    if (!result.cancelled || sequence !== state.voiceSequence) {
      if (sequence === state.voiceSequence) { state.voiceBusy = false; startVoiceRecognition(); }
      return;
    }
    await playSpeech(message);
  } catch (error) {
    if (sequence === state.voiceSequence) {
      state.voiceBusy = false;
      state.completedSearchId = null;
      setVoiceStatus(`Không kết thúc được lượt tìm: ${error.message}`, "error");
      startVoiceRecognition();
    }
  }
}

let nearbyLoaded = false;
let nearbyLoading = false;

async function loadNearbyFacilities(refresh = false) {
  if (nearbyLoading || (nearbyLoaded && !refresh)) return;
  const status = $("nearbyFacilitiesStatus");
  const results = $("nearbyFacilitiesResults");
  if (!navigator.geolocation) {
    status.textContent = "Trình duyệt chưa hỗ trợ lấy vị trí. Bạn có thể tìm theo khu vực bên dưới.";
    return;
  }
  nearbyLoading = true;
  const button = $("nearbyFacilitiesRefresh");
  button.disabled = true;
  status.textContent = "Đang lấy vị trí hiện tại…";
  results.replaceChildren();
  try {
    const { coords } = await new Promise((resolve, reject) => {
      navigator.geolocation.getCurrentPosition(resolve, reject, { timeout: 10000, maximumAge: refresh ? 0 : 60000 });
    });
    status.textContent = "Đang tìm cơ sở y tế…";
    const params = new URLSearchParams({ latitude: coords.latitude, longitude: coords.longitude });
    const { groups, radius_m } = await api(`/api/v1/care/nearby-facilities?${params}`);
    const labels = { hospital: "Bệnh viện", clinic: "Phòng khám", pharmacy: "Nhà thuốc" };
    for (const [kind, label] of Object.entries(labels)) {
      const heading = document.createElement("h4");
      heading.textContent = label;
      const list = document.createElement("ul");
      for (const facility of groups[kind]) {
        const row = document.createElement("li");
        const distance = facility.distance_m < 1000
          ? `${facility.distance_m} m`
          : `${(facility.distance_m / 1000).toLocaleString("vi-VN", { maximumFractionDigits: 1 })} km`;
        const link = document.createElement("a");
        link.className = "button button-secondary";
        link.href = facility.map_url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = "Mở bản đồ";
        link.setAttribute("aria-label", `Mở bản đồ: ${facility.name}`);
        row.append(`${facility.name} · ${distance} `, link);
        list.append(row);
      }
      if (!list.children.length) {
        const row = document.createElement("li");
        row.textContent = "Chưa có kết quả trong dữ liệu bản đồ.";
        list.append(row);
      }
      results.append(heading, list);
    }
    nearbyLoaded = true;
    status.textContent = `Kết quả gần nhất trong bán kính ${radius_m / 1000} km.`;
  } catch (error) {
    nearbyLoaded = false;
    status.textContent = error.code === 1
      ? "Bạn chưa cấp quyền vị trí. Hãy cấp quyền rồi chọn Cập nhật vị trí."
      : (error.message || "Chưa lấy được vị trí. Hãy thử lại hoặc tìm theo khu vực bên dưới.");
  } finally {
    nearbyLoading = false;
    button.disabled = false;
  }
}

function switchTab(name) {
  if (!TAB_LABELS[name]) return;
  document.querySelectorAll(".nav-link, .panel").forEach((element) => element.classList.remove("active"));
  document.querySelectorAll(`.nav-link[data-tab="${name}"]`).forEach((element) => element.classList.add("active"));
  $(name).classList.add("active");
  document.body.dataset.activeTab = name;
  $("breadcrumbPage").textContent = TAB_LABELS[name];
  if (name === "care" && !$("servicesContent").hidden) void loadNearbyFacilities();
  if (name === "care") void refreshReminders();
  history.replaceState(null, "", `#${name}`);
  requestAnimationFrame(() => {
    if (state.lastResult) drawOverlay(state.lastResult);
  });
}

function localDateKey(date = new Date()) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

async function migrateLegacyBrowserCareData() {
  const marker = "echocare.sqlite-migrated.v1";
  if (localStorage.getItem(marker)) return;
  try {
    const [profile, medicationResult, notes] = await Promise.all([
      api("/api/v1/care/profile"),
      api(`/api/v1/care/medications?day=${localDateKey()}`),
      api("/api/v1/care/notes"),
    ]);
    const oldProfile = JSON.parse(localStorage.getItem("echocare.profile.v1") || "null");
    if (oldProfile && !profile.patient.full_name && !profile.caregiver.full_name) {
      await api("/api/v1/care/profile", { method: "PUT", body: JSON.stringify({
        caregiver: { full_name: oldProfile.guardianName || "", phone: oldProfile.guardianPhone || "", email: oldProfile.guardianEmail || "" },
        patient: { full_name: oldProfile.patientName || "", date_of_birth: oldProfile.patientDob || "", vision_status: oldProfile.vision || "", medical_notes: oldProfile.medical || "" },
      }) });
    }
    const oldMeds = JSON.parse(localStorage.getItem("echocare.medications.v1") || "[]");
    const migrated = [];
    if (Array.isArray(oldMeds)) {
      for (const item of oldMeds) {
        if (!item.name || !/^([01]\d|2[0-3]):[0-5]\d$/.test(item.time || "")) continue;
        const medication = medicationResult.items.find((saved) => saved.name === item.name && saved.dose === (item.dose || "") && saved.reminder_time === item.time)
          || await api("/api/v1/care/medications", { method: "POST", body: JSON.stringify({ name: item.name, dose: item.dose || "", reminder_time: item.time }) });
        migrated.push({ ...medication, takenOn: item.takenOn });
      }
    }
    for (let index = 0; index < migrated.length; index += 1) {
      if (migrated[index].takenOn === localDateKey() && migrated[index].today_status !== "taken") {
        await api(`/api/v1/care/medications/${migrated[index].id}/taken`, { method: "POST", body: JSON.stringify({ day: localDateKey() }) });
      }
    }
    const oldNote = localStorage.getItem("echocare.health-note.v1") || "";
    if (oldNote && !notes.items.length) await api("/api/v1/care/notes", { method: "POST", body: JSON.stringify({ note: oldNote }) });
    localStorage.setItem(marker, "done");
  } catch (error) {
    console.warn("Local care data migration will retry on next load:", error);
  }
}

async function refreshCareData() {
  try {
    const day = localDateKey();
    const [profile, medicationResult, notes, eventResult, records] = await Promise.all([
      api("/api/v1/care/profile"),
      api(`/api/v1/care/medications?day=${day}`),
      api("/api/v1/care/notes"),
      api("/api/v1/care/events?limit=100"),
      api("/api/v1/care/medical-records"),
    ]);
    state.careProfile = profile;
    state.medications = medicationResult.items || [];
    renderCareData();
    renderCareEvents(eventResult.items || []);
    renderMedicalRecords(records);
    loadMedicalContacts();
    if (!$('profileFormSection').contains(document.activeElement)) {
      const patient = profile.patient || {};
      $("profilePatientName").value = patient.full_name || "";
      $("profilePatientDob").value = patient.date_of_birth || "";
      $("profileVision").value = patient.vision_status || "";
      $("profileMedical").value = patient.medical_notes || "";
    }
    if (!$("profileGuardianName").matches(":focus") && !$("profileGuardianPhone").matches(":focus") && !$("profileGuardianEmail").matches(":focus")) {
      const caregiver = profile.caregiver || {};
      $("profileGuardianName").value = caregiver.full_name || "";
      $("profileGuardianPhone").value = caregiver.phone || "";
      $("profileGuardianEmail").value = caregiver.email || "";
    }
    if (document.activeElement !== $("healthNote")) $("healthNote").value = notes.items?.[0]?.note || "";
  } catch (error) {
    $("profileStatus").textContent = `Không tải được dữ liệu chăm sóc: ${error.message}`;
  }
}

function renderMedicalRecords(records) {
  const groups = [["conditions", "conditionList", (x) => `${x.name} · ${x.status === "past" ? "Tiền sử" : "Đang theo dõi"}${x.diagnosed_on ? ` · ${x.diagnosed_on}` : ""}${x.notes ? ` · ${x.notes}` : ""}`], ["allergies", "allergyList", (x) => `${x.allergen}${x.reaction ? ` · Phản ứng: ${x.reaction}` : ""}${x.severity ? ` · ${x.severity}` : ""}${x.notes ? ` · ${x.notes}` : ""}`], ["history", "historyList", (x) => `${x.event_type}${x.event_date ? ` · ${x.event_date}` : ""}${x.facility ? ` · ${x.facility}` : ""}${x.notes ? ` · ${x.notes}` : ""}`]];
  for (const [kind, elementId, describe] of groups) {
    const container = $(elementId); container.replaceChildren(); const items = records[kind] || [];
    if (!items.length) { const empty = document.createElement("p"); empty.className = "form-hint"; empty.textContent = "Chưa có dữ liệu."; container.append(empty); }
    for (const item of items) {
      const row = document.createElement("div"); row.className = "record-row";
      const text = document.createElement("span"); text.textContent = describe(item);
      const remove = document.createElement("button"); remove.type = "button"; remove.className = "text-button"; remove.textContent = "Xóa";
      remove.addEventListener("click", async () => { await api(`/api/v1/care/medical-records/${kind}/${item.id}`, { method: "DELETE" }); await refreshCareData(); });
      row.append(text, remove); container.append(row);
    }
  }
}

async function loadMedicalContacts() {
  try {
    const result = await api("/api/v1/care/medical-contacts"); const list = $("medicalContacts"); list.replaceChildren();
    if (!result.items.length) { list.textContent = "Chưa có liên hệ. Hãy thêm số đã xác nhận."; return; }
    for (const item of result.items) {
      const row = document.createElement("div"); row.className = "record-row medical-contact-row"; const detail = document.createElement("div");
      const name = document.createElement("strong"); name.textContent = item.name;
      const meta = document.createElement("p"); meta.textContent = [item.specialty, item.phone, item.address, item.area, item.hours, item.notes].filter(Boolean).join(" · "); detail.append(name, meta);
      if (item.phone) { const call = document.createElement("a"); call.href = `tel:${item.phone.replace(/[^+\d]/g, "")}`; call.className = "button button-secondary"; call.textContent = "Gọi"; detail.append(call); }
      const remove = document.createElement("button"); remove.className = "text-button"; remove.textContent = "Xóa";
      remove.addEventListener("click", async () => { await api(`/api/v1/care/medical-contacts/${item.id}`, { method: "DELETE" }); await loadMedicalContacts(); });
      row.append(detail, remove); list.append(row);
    }
  } catch (error) { $("medicalContacts").textContent = error.message; }
}

function weatherDescription(code) {
  if (code === 0) return "Trời quang"; if ([1, 2, 3].includes(code)) return "Ít mây đến nhiều mây";
  if ([45, 48].includes(code)) return "Có sương mù"; if ([51, 53, 55, 56, 57].includes(code)) return "Mưa phùn";
  if ([61, 63, 65, 66, 67, 80, 81, 82].includes(code)) return "Có mưa"; if ([71, 73, 75, 77, 85, 86].includes(code)) return "Có tuyết";
  if ([95, 96, 99].includes(code)) return "Có dông"; return "Không rõ điều kiện";
}

async function refreshWeather() {
  $("weatherStatus").textContent = "Đang tải thời tiết…";
  try {
    $("weatherStatus").textContent = "Đang xác định vị trí hiện tại…";
    if (!navigator.geolocation) throw new Error("Trình duyệt không hỗ trợ xác định vị trí.");
    const position = await new Promise((resolve, reject) => navigator.geolocation.getCurrentPosition(resolve, reject, { enableHighAccuracy: true, timeout: 10000, maximumAge: 300000 }));
    state.weatherLocation = { latitude: position.coords.latitude, longitude: position.coords.longitude };
    const data = await api(`/api/v1/weather/current?latitude=${encodeURIComponent(state.weatherLocation.latitude)}&longitude=${encodeURIComponent(state.weatherLocation.longitude)}`);
    $("weatherLocationTitle").textContent = "Vị trí hiện tại (ước tính)"; const current = data.current, daily = data.daily, details = $("weatherDetails"); details.replaceChildren(); details.hidden = false;
    const now = document.createElement("div"); now.className = "weather-current"; const temp = document.createElement("strong"); temp.textContent = `${Math.round(current.temperature_2m)}°C`;
    const desc = document.createElement("span"); desc.textContent = `${weatherDescription(current.weather_code)} · Cảm giác ${Math.round(current.apparent_temperature)}°C · Ẩm ${current.relative_humidity_2m}%`; now.append(temp, desc); details.append(now);
    const forecast = document.createElement("div"); forecast.className = "weather-forecast";
    for (let i = 0; i < (daily.time || []).length; i += 1) { const day = document.createElement("div"); day.className = "weather-day"; const date = document.createElement("strong"); date.textContent = new Date(`${daily.time[i]}T12:00:00`).toLocaleDateString("vi-VN", { weekday: "short", day: "numeric", month: "numeric" }); const info = document.createElement("span"); info.textContent = `${weatherDescription(daily.weather_code[i])} · ${Math.round(daily.temperature_2m_min[i])}°–${Math.round(daily.temperature_2m_max[i])}° · Mưa ${daily.precipitation_probability_max?.[i] ?? "—"}%`; day.append(date, info); forecast.append(day); }
    const accuracy = Number.isFinite(position.coords.accuracy) ? ` · Sai số vị trí khoảng ${Math.round(position.coords.accuracy)} m` : "";
    details.append(forecast); $("weatherStatus").textContent = `${data.cached ? "Dữ liệu đã lưu tạm · " : ""}Cập nhật ${formatTime(data.fetched_at, true)}${accuracy}`;
  } catch (error) {
    $("weatherDetails").hidden = true;
    $("weatherLocationTitle").textContent = "Chưa xác định vị trí";
    const reason = error.code === 1 ? "Bạn chưa cấp quyền vị trí. Hãy cho phép vị trí trên trình duyệt rồi bấm Làm mới." : error.message || "Không lấy được vị trí.";
    $("weatherStatus").textContent = `Chưa thể tải thời tiết: ${reason}`;
  }
}

function renderCareData() {
  const patient = state.careProfile.patient || {};
  const meds = state.medications;
  $("patientNameQuick").textContent = patient.full_name || "Chưa có hồ sơ";
  $("patientGreeting").textContent = patient.full_name ? patient.full_name.split(/\s+/).slice(-2).join(" ") : "gia đình";
  $("patientConditionQuick").textContent = patient.vision_status || patient.medical_notes || "Thêm thông tin người được chăm sóc";
  const today = localDateKey();
  const taken = meds.filter((item) => item.today_status === "taken").length;
  const pending = meds.filter((item) => item.today_status !== "taken");
  $("medicationProgress").textContent = `${taken}/${meds.length} lịch đã xác nhận`;
  $("medicationProgressDetail").textContent = meds.length ? "Trạng thái hôm nay" : "Chưa có lịch dùng thuốc";
  const next = pending[0];
  $("nextMedicationName").textContent = next ? next.name : meds.length ? "Đã xác nhận lịch hôm nay" : "Chưa có lịch nhắc";
  $("nextMedicationDose").textContent = next ? next.dose || "Theo hướng dẫn đã lưu" : "Thêm giờ nhắc trong mục Chăm sóc";
  $("nextMedicationTime").textContent = next?.reminder_time || "—";

  const schedule = $("medicationSchedule");
  schedule.replaceChildren();
  if (!meds.length) schedule.innerHTML = '<div class="care-empty">Chưa có lịch thuốc.</div>';
  for (const item of meds) {
    const row = document.createElement("div"); row.className = "schedule-row";
    const time = document.createElement("time"); time.textContent = item.reminder_time;
    const detail = document.createElement("div"); detail.className = "schedule-copy";
    const name = document.createElement("strong"); name.textContent = item.name;
    const dose = document.createElement("span"); dose.textContent = item.dose || "Theo hướng dẫn đã lưu";
    detail.append(name, dose);
    const status = document.createElement("button");
    status.className = `button ${item.today_status === "taken" ? "button-taken" : "button-secondary"}`;
    status.textContent = item.today_status === "taken" ? "Đã uống" : "Đánh dấu đã uống";
    status.disabled = item.today_status === "taken";
    status.addEventListener("click", async () => {
      await api(`/api/v1/care/medications/${item.id}/taken`, { method: "POST", body: JSON.stringify({ day: today }) });
      await refreshCareData();
    });
    const remove = document.createElement("button");
    remove.className = "schedule-remove"; remove.textContent = "Gỡ"; remove.title = `Gỡ lịch ${item.name}`;
    remove.addEventListener("click", async () => {
      if (!window.confirm(`Gỡ lịch nhắc ${item.name}?`)) return;
      await api(`/api/v1/care/medications/${item.id}`, { method: "DELETE" });
      await refreshCareData();
    });
    row.append(time, detail, status, remove); schedule.append(row);
  }
}

function renderCareEvents(events) {
  const list = $("careEvents"); list.replaceChildren();
  if (!events.length) { list.innerHTML = '<li class="log-empty">Chưa có cập nhật chăm sóc.</li>'; return; }
  for (const event of events) {
    const row = document.createElement("li"); row.className = "care-journal-row";
    const time = document.createElement("time"); time.textContent = formatTime(event.created_at, true);
    const detail = document.createElement("span"); detail.textContent = event.message;
    row.append(time, detail); list.append(row);
  }
  const latestStatus = events.find((event) => event.event_type.startsWith("patient_"));
  $("patientStatusCurrent").textContent = latestStatus?.message.replace("Gia đình ghi nhận người thân ", "") || "Chưa cập nhật";
}

async function checkMedicationReminders() {
  const now = new Date();
  const today = localDateKey(now);
  const minute = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
  if (state.voiceBusy || document.hidden) return;
  const item = state.medications.find((entry) =>
    entry.reminder_time <= minute && entry.today_status == null && !entry.reminded_today);
  if (!item) return;
  try { state.recognition?.abort(); } catch { /* Mic already idle. */ }
  await playSpeech(`Đến giờ uống ${item.name}. Làm theo hướng dẫn đã được gia đình xác nhận.`, () => {
    item.reminded_today = true;
    void api(`/api/v1/care/medications/${item.id}/reminder`, {
      method: "POST", body: JSON.stringify({ day: today }),
    }).then(refreshCareData).catch(console.warn);
  });
}

async function setCameraStatus(status) {
  try {
    await api("/api/v1/camera/status", { method: "POST", body: JSON.stringify({ status }) });
  } catch {
    // Camera permissions still need to be released if the backend is unreachable.
  }
  $("cameraLiveBadge").classList.toggle("on", status === "running");
  $("cameraLiveBadge").querySelector("span").textContent = status === "running" ? "CAMERA LIVE" : "CAMERA OFF";
  $("navCameraDot").classList.toggle("on", status === "running");
  $("videoPlaceholder").classList.toggle("hidden", status === "running");
  updateCameraButtons(status === "running");
}

function updateCameraButtons(isRunning) {
  $("cameraPageLabel").textContent = isRunning ? "Tắt camera" : "Bật camera";
}

async function startCamera() {
  if (state.stream) return;
  switchTab("camera");
  const session = ++state.cameraSession;
  try {
    const health = await api("/health");
    if (health.model !== "ready") {
      throw new Error(`YOLO chưa sẵn sàng. Kiểm tra checkpoint: ${health.model_path}`);
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Trình duyệt không hỗ trợ camera hoặc cần mở ứng dụng qua localhost/HTTPS.");
    }
    const opened = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 960 } }, audio: false,
    });
    if (session !== state.cameraSession) {
      opened.getTracks().forEach((track) => track.stop());
      return;
    }
    state.stream = opened;
    state.lastFrameAt = 0;
    preview.srcObject = opened;
    await preview.play();
    state.frameErrors = 0;
    $("stageStatus").textContent = "Đang nhận diện";
    await setCameraStatus("running");
    sendFrame(session);
  } catch (error) {
    if (session !== state.cameraSession) return;
    state.stream?.getTracks().forEach((track) => track.stop());
    state.stream = null;
    preview.srcObject = null;
    $("stageStatus").textContent = "Không mở được camera";
    $("searchStatus").textContent = error.message;
    await setCameraStatus("error");
  }
}

async function stopCamera() {
  state.cameraSession += 1;
  cancelWalkingVoice();
  state.frameRequest?.abort();
  state.frameRequest = null;
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
    preview.srcObject = null;
  }
  state.busy = false;
  state.lastFrameAt = 0;
  state.lastResult = null;
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  await setCameraStatus("stopped");
  $("stageStatus").textContent = "Đang chờ camera";
}

async function sendFrame(session) {
  if (!state.stream || session !== state.cameraSession) return;
  if (state.busy || preview.readyState < 2) {
    setTimeout(() => sendFrame(session), 150);
    return;
  }
  state.busy = true;
  const startedAt = performance.now();
  const controller = new AbortController();
  state.frameRequest = controller;
  const deadline = setTimeout(() => controller.abort(), 5000);
  try {
    const scale = Math.min(1, 960 / preview.videoWidth);
    const width = Math.round(preview.videoWidth * scale);
    const height = Math.round(preview.videoHeight * scale);
    if (uploadCanvas.width !== width) uploadCanvas.width = width;
    if (uploadCanvas.height !== height) uploadCanvas.height = height;
    uploadContext.drawImage(preview, 0, 0, uploadCanvas.width, uploadCanvas.height);
    const blob = await new Promise((resolve) => uploadCanvas.toBlob(resolve, "image/jpeg", 0.68));
    if (!blob || session !== state.cameraSession) return;
    const response = await fetch("/api/v1/vision/frame", {
      method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob, signal: controller.signal,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Không xử lý được frame.");
    if (session !== state.cameraSession) return;
    state.frameErrors = 0;
    renderResult(result);
  } catch (error) {
    if (session === state.cameraSession) {
      cancelWalkingVoice();
      state.frameErrors += 1;
      $("stageStatus").textContent = "Mất kết nối nhận diện — không có kết quả mới";
      state.lastFrameAt = 0;
      state.lastResult = null;
      overlayContext.clearRect(0, 0, overlay.width, overlay.height);
      $("guidance").textContent = "Không có frame mới để kiểm tra vật cản. Dừng lại và quan sát trực tiếp.";
      $("searchStatus").textContent = error.message;
    }
  } finally {
    clearTimeout(deadline);
    if (state.frameRequest === controller) {
      state.frameRequest = null;
      state.busy = false;
    }
    if (state.stream && session === state.cameraSession) {
      const delay = state.frameErrors ? Math.min(8000, 450 * (2 ** Math.min(state.frameErrors, 4))) : Math.max(60, 450 - (performance.now() - startedAt));
      setTimeout(() => sendFrame(session), delay);
    }
  }
}

function startVoiceRecognition() {
  if (!state.recognition || $("appShell").hidden || state.voiceBusy || state.recognitionBlocked || document.hidden) return;
  clearTimeout(state.recognitionTimer);
  state.recognitionTimer = null;
  try {
    state.recognition.start();
  } catch {
    scheduleVoiceRecognitionRestart(800);
  }
}

function scheduleVoiceRecognitionRestart(delay = 500) {
  clearTimeout(state.recognitionTimer);
  state.recognitionTimer = setTimeout(() => {
    state.recognitionTimer = null;
    if (state.voiceBusy) return scheduleVoiceRecognitionRestart(700);
    startVoiceRecognition();
  }, delay);
}

function handleSseEvent(eventType, event) {
  const payload = JSON.parse(event.data);
  if (eventType === "frame_result") {
    const result = payload.data.frame_result;
    renderResult(result);
    if (payload.data.search?.guidance && state.lastResult?.timestamp === result?.timestamp) renderSearch(payload.data.search);
    return;
  }
  if (eventType === "camera_status") {
    const running = payload.data.camera === "running";
    $("stageStatus").textContent = running ? "Đang nhận frame" : "Đang chờ camera";
    if (!running) {
      state.lastFrameAt = 0;
      state.lastResult = null;
      overlayContext.clearRect(0, 0, overlay.width, overlay.height);
      state.searchTarget = "";
      state.lastGuidance = "";
    }
    $("videoPlaceholder").classList.toggle("hidden", running);
    updateCameraButtons(running);
    return;
  }
  if (eventType === "search_started") {
    renderSearch(payload.data);
    return;
  }
  if (eventType === "search_cancelled") {
    if (!payload.data.search_id || payload.data.search_id === state.activeSearchId) {
      state.searchTarget = "";
      state.pendingSearch = null;
      state.activeSearchId = null;
    }
  }

}

function initializeVoice() {
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Recognition) {
    setVoiceStatus("Trình duyệt này không hỗ trợ nhận dạng tiếng nói.", "error");
    return;
  }
  state.recognition = new Recognition();
  state.recognition.lang = "vi-VN";
  state.recognition.continuous = false;
  state.recognition.interimResults = false;
  state.recognition.maxAlternatives = 1;
  state.recognition.onstart = () => {
    const prompt = reminderDraft
      ? (reminderDraft.step === "period" ? "Đang nghe. Hãy nói sáng, chiều hoặc tối." : "Đang nghe xác nhận. Hãy nói xác nhận hoặc không.")
      : "Đang nghe. Hãy nói lệnh tìm vật, đọc báo, mở nhạc hoặc đặt lịch.";
    if (state.voiceTask !== "error") setVoiceStatus(prompt, "listening");
    $("searchStatusDot").className = "status-mini-dot active";
  };
  state.recognition.onresult = (event) => {
    state.recognitionRetry = 0;
    const text = event.results[0][0].transcript;
    if (state.voiceBusy) return;
    dispatchVoiceCommand(text);
  };
  state.recognition.onerror = (event) => {
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      state.recognitionBlocked = true;
      clearTimeout(state.recognitionTimer);
      setVoiceStatus("Hãy cấp quyền mic trong cài đặt trang rồi bật mic lại.", "error");
      $("searchStatusDot").className = "status-mini-dot error";
      return;
    }
    if (event.error === "aborted") return;
    setVoiceStatus(`Mic tạm ngắt (${event.error}). Đang thử kết nối lại.`, "error");
    state.recognitionRetry += 1;
    const retryDelay = Math.min(5000, 400 * (2 ** Math.min(state.recognitionRetry, 4)));
    scheduleVoiceRecognitionRestart(retryDelay);
  };
  state.recognition.onend = () => {
    if (!$("appShell").hidden && !state.voiceBusy && !state.recognitionBlocked) {
      if (!state.recognitionTimer) scheduleVoiceRecognitionRestart(350);
    }
    if (!state.voiceBusy) {
      $("searchStatusDot").className = "status-mini-dot";
      if (["listening", "working"].includes(state.voiceTask)) setVoiceStatus("Mic sẵn sàng. Hãy nói tìm đồ vật, đọc báo hoặc mở nhạc.", "idle");
    }
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(state.recognitionTimer);
      state.recognitionTimer = null;
      try { state.recognition.abort(); } catch { /* Recognition already ended. */ }
    } else {
      startVoiceRecognition();
    }
  });
}

function bindInteractions() {
  document.querySelectorAll(".nav-link").forEach((button) => {
    button.addEventListener("click", () => switchTab(button.dataset.tab));
  });
  document.querySelectorAll("[data-open-tab]").forEach((button) => {
    button.addEventListener("click", () => switchTab(button.dataset.openTab));
  });
  document.querySelectorAll("[data-open-profile]").forEach((button) => {
    button.addEventListener("click", () => {
      switchTab("care");
      requestAnimationFrame(() => $("profileFormSection").scrollIntoView({ behavior: "smooth", block: "start" }));
    });
  });
  $("careSectionSelect").addEventListener("change", () => {
    const services = $("careSectionSelect").value === "servicesContent";
    $("careContent").hidden = services;
    $("servicesContent").hidden = !services;
    if (services) void loadNearbyFacilities();
  });
  $("guardianProfileButton").addEventListener("click", () => {
    if (!$('guardianDialog').open) $('guardianDialog').showModal();
  });
  document.querySelectorAll("[data-open-camera]").forEach((button) => {
    button.addEventListener("click", startCamera);
  });
  $("cameraPageAction").addEventListener("click", () => state.stream ? stopCamera() : startCamera());
  $("medicationForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = { name: $("medicationName").value.trim(), dose: $("medicationDose").value.trim(), reminder_time: $("medicationTime").value };
    await api("/api/v1/care/medications", { method: "POST", body: JSON.stringify(payload) });
    event.target.reset();
    $("medicationTime").value = "08:00";
    await refreshCareData();
  });
  const bindRecordForm = (formId, kind, build) => $(formId).addEventListener("submit", async (event) => {
    event.preventDefault();
    try { await api(`/api/v1/care/medical-records/${kind}`, { method: "POST", body: JSON.stringify(build()) }); event.target.reset(); await refreshCareData(); }
    catch (error) { $("profileStatus").textContent = error.message; }
  });
  bindRecordForm("conditionForm", "conditions", () => ({ name: $("conditionName").value.trim(), diagnosed_on: $("conditionDate").value, status: $("conditionStatus").value, notes: $("conditionNotes").value.trim(), source: "family" }));
  bindRecordForm("allergyForm", "allergies", () => ({ allergen: $("allergyName").value.trim(), reaction: $("allergyReaction").value.trim(), severity: $("allergySeverity").value, notes: $("allergyNotes").value.trim() }));
  bindRecordForm("historyForm", "history", () => ({ event_type: $("historyType").value.trim(), event_date: $("historyDate").value, facility: $("historyFacility").value.trim(), notes: $("historyNotes").value.trim() }));
  $("medicalContactForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = { name: $("contactName").value.trim(), service_type: $("contactType").value, specialty: $("contactSpecialty").value.trim(), phone: $("contactPhone").value.trim(), address: $("contactAddress").value.trim(), area: $("contactArea").value.trim(), hours: $("contactHours").value.trim(), notes: $("contactNotes").value.trim() };
    try { await api("/api/v1/care/medical-contacts", { method: "POST", body: JSON.stringify(payload) }); event.target.reset(); await loadMedicalContacts(); }
    catch (error) { $("medicalContacts").textContent = error.message; }
  });
  $("nearbyFacilitiesRefresh").addEventListener("click", () => loadNearbyFacilities(true));
  $("facilitySearchForm").addEventListener("submit", (event) => {
    event.preventDefault(); const query = `${$("facilitySpecialty").value} ${$("facilityArea").value.trim()}`;
    window.open(`https://www.openstreetmap.org/search?query=${encodeURIComponent(query)}`, "_blank", "noopener");
  });
  $("weatherRefresh").addEventListener("click", () => refreshWeather(true));
  $("saveProfile").addEventListener("click", async () => {
    const payload = {
      caregiver: state.careProfile.caregiver || {},
      patient: { full_name: $("profilePatientName").value.trim(), date_of_birth: $("profilePatientDob").value, vision_status: $("profileVision").value.trim(), medical_notes: $("profileMedical").value.trim() },
    };
    await api("/api/v1/care/profile", { method: "PUT", body: JSON.stringify(payload) });
    $("profileStatus").textContent = "Đã lưu hồ sơ vào SQLite.";
    await refreshCareData();
  });
  $("saveGuardianProfile").addEventListener("click", async () => {
    const payload = {
      caregiver: { full_name: $("profileGuardianName").value.trim(), phone: $("profileGuardianPhone").value.trim(), email: $("profileGuardianEmail").value.trim() },
      patient: state.careProfile.patient || {},
    };
    try {
      await api("/api/v1/care/profile", { method: "PUT", body: JSON.stringify(payload) });
      $("guardianProfileStatus").textContent = "Đã lưu thông tin người giám hộ.";
      await refreshCareData();
      $("guardianDialog").close();
    } catch (error) { $("guardianProfileStatus").textContent = error.message; }
  });
  $("saveHealthNote").addEventListener("click", () => {
    api("/api/v1/care/notes", { method: "POST", body: JSON.stringify({ note: $("healthNote").value }) })
      .then(() => { $("healthNoteStatus").textContent = "Đã lưu ghi chú vào SQLite."; refreshCareData(); })
      .catch((error) => { $("healthNoteStatus").textContent = error.message; });
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (state.voiceBusy) {
      event.preventDefault();
      stopVoicePlayback("Đã dừng phát bằng phím Escape.");
      return;
    }
    if (state.recognition) {
      try { state.recognition.abort(); } catch { /* Recognition already ended. */ }
      setVoiceStatus("Đã hủy nghe.", "idle");
    }
  });
  $("simulateImpactButton").addEventListener("click", sendSimulatedAlert);
  $("loginForm").addEventListener("submit", (event) => submitAuth(event, "login"));
  $("registerForm").addEventListener("submit", (event) => submitAuth(event, "register"));
  $("authSwitch").addEventListener("click", () => setAuthMode($("loginForm").hidden ? "login" : "register"));
  $("logoutButton").addEventListener("click", async () => {
    await fetch("/api/v1/auth/logout", { method: "POST" });
    location.reload();
  });
}

function connectEvents() {
  const source = new EventSource("/api/v1/events");
  const eventTypes = ["frame_result", "camera_status", "search_started", "search_cancelled"];
  for (const type of eventTypes) source.addEventListener(type, (event) => handleSseEvent(type, event));
  source.onopen = () => setConnection("connected", "Đang trực tuyến");
  source.onerror = () => setConnection("disconnected", "Đang kết nối lại");
}

async function refreshSnapshot() {
  try {
    renderSnapshot(await api("/api/v1/dashboard/snapshot"));
    setConnection("connected", "Đang trực tuyến");
  } catch {
    setConnection("disconnected", "Mất kết nối");
  }
}

function updateClocks() {
  const now = new Date();
  $("localClock").textContent = now.toLocaleDateString("vi-VN", { weekday: "short", day: "2-digit", month: "short" }) + " · " + now.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
  $("videoClock").textContent = now.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const careDate = now.toLocaleDateString("vi-VN", { weekday: "long", day: "2-digit", month: "long" });
  if ($("careTodayDateFull")) $("careTodayDateFull").textContent = careDate;
}

async function initialize() {
  window.setInterval(setCameraFeedStale, 1000);
  bindInteractions();
  initializeVoice();
  let session;
  try {
    const response = await fetch("/api/v1/auth/session");
    session = await response.json();
  } catch (error) {
    $("authGate").hidden = false;
    $("authTitle").textContent = "Không kết nối được";
    $("authDescription").textContent = "Khởi động máy chủ rồi tải lại trang.";
    $("authError").textContent = error.message;
    return;
  }
  if (!session.authenticated) {
    $("authGate").hidden = false;
    setAuthMode(session.registered ? "login" : "register");
    return;
  }
  enterDashboard(session.account);
}

function setAuthMode(mode) {
  const registering = mode === "register";
  $("loginForm").hidden = registering;
  $("registerForm").hidden = !registering;
  $("authTitle").textContent = registering ? "Tạo tài khoản gia đình" : "Đăng nhập";
  $("authDescription").textContent = registering ? "Tài khoản này lưu hồ sơ chăm sóc trên máy chủ cục bộ." : "Đăng nhập để xem thông tin chăm sóc.";
  $("authSwitch").textContent = registering ? "Đã có tài khoản? Đăng nhập" : "Chưa có tài khoản? Đăng ký";
  $("authError").textContent = "";
}

async function submitAuth(event, mode) {
  event.preventDefault();
  const payload = mode === "register"
    ? {
        full_name: $("registerName").value.trim(), email: $("registerEmail").value.trim(),
        phone: $("registerPhone").value.trim(), password: $("registerPassword").value,
        patient: {
          full_name: $("registerPatientName").value.trim(), date_of_birth: $("registerPatientDob").value,
          vision_status: $("registerVision").value.trim(), medical_notes: $("registerMedical").value.trim(),
        },
      }
    : { email: $("loginEmail").value.trim(), password: $("loginPassword").value };
  try {
    const response = await fetch(`/api/v1/auth/${mode}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Không thể đăng nhập.");
    enterDashboard(result.account);
  } catch (error) {
    $("authError").textContent = error.message;
  }
}

function enterDashboard(account) {
  $("authGate").hidden = true;
  $("appShell").hidden = false;
  $("accountName").textContent = account?.full_name || "Người giám hộ";
  const emailInput = $("profileGuardianEmail");
  if (emailInput && account?.email) emailInput.value = account.email;
  const requestedTab = location.hash.slice(1);
  switchTab(TAB_LABELS[requestedTab] ? requestedTab : "overview");
  refreshSnapshot();
  migrateLegacyBrowserCareData().then(refreshCareData);
  connectEvents();
  // The wearable camera is the primary interaction surface; start it as soon
  // as the authenticated session is ready and let the browser request access.
  startVoiceRecognition();
  void refreshWeather();
  void startCamera();
  updateClocks();
  setInterval(updateClocks, 1000);
  checkMedicationReminders();
  setInterval(checkMedicationReminders, 15000);
  void refreshReminders();
  void checkHabitReminders();
  setInterval(checkHabitReminders, 2000);
  setInterval(() => { if (!document.hidden) refreshReminders(); }, 15000);
  setInterval(() => { if (!document.hidden) refreshSnapshot(); }, 10000);
  setInterval(() => { if (!document.hidden) refreshCareData(); }, 20000);
  window.addEventListener("resize", () => {
    if (state.lastResult) requestAnimationFrame(() => drawOverlay(state.lastResult));
  });
  window.addEventListener("pagehide", () => {
    if (!state.stream) return;
    state.stream.getTracks().forEach((track) => track.stop());
    navigator.sendBeacon("/api/v1/camera/status", new Blob([JSON.stringify({ status: "stopped" })], { type: "application/json" }));
  });
}

async function sendSimulatedAlert() {
  const button = $("simulateImpactButton");
  if (button.disabled) return;
  const status = $("sensorAlertStatus");
  button.disabled = true;
  status.hidden = false;
  status.textContent = "Đang gửi email kiểm tra…";
  try {
    const result = await api("/api/v1/care/alerts/acceleration", {
      method: "POST", body: JSON.stringify({ simulated: true }),
    });
    status.textContent = result.email_sent ? "Đã gửi email kiểm tra." : result.reason;
  } catch (error) {
    status.textContent = `Chưa gửi được email: ${error.message}`;
  } finally {
    button.disabled = false;
  }
}

initialize();
