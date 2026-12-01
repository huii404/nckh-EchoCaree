    const logBox = document.getElementById("logBox");
    function log(msg) {
      const line = `[${new Date().toLocaleTimeString()}] ${msg}`;
      // Voice transcripts and RSS text are external input; render them as text, never as HTML.
      logBox.insertBefore(document.createElement("br"), logBox.firstChild);
      logBox.insertBefore(document.createTextNode(line), logBox.firstChild);
      while (logBox.childNodes.length > 200) logBox.removeChild(logBox.lastChild);
    }

    // 1. CẤU HÌNH WEBSOCKET KẾT NỐI SERVER
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${location.host}/ws/phone_stream`;
    let ws = null;
    let wsReconnectTimer = null;
    let waitingForPhoneSlot = false;
    let phoneSessionAccepted = false;
    const connBadge = document.getElementById("connBadge");
    let lastProximityAlertTime = 0;
    let lastCurrencyAnnounceTime = 0;
    let latestGpsPayload = null;

    function connectWs() {
      if (ws && (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN)) return;
      const socket = new WebSocket(wsUrl);
      ws = socket;
      socket.binaryType = "arraybuffer";

      socket.onopen = () => {
        if (ws !== socket) return;
        connBadge.textContent = "Đang xác nhận phiên...";
        connBadge.className = "badge badge-offline";
      };

      socket.onclose = () => {
        if (ws !== socket) return;
        phoneSessionAccepted = false;
        connBadge.textContent = waitingForPhoneSlot ? "Đang chờ điện thoại hiện tại" : "Mất Kết Nối";
        connBadge.className = "badge badge-offline";
        if (!wsReconnectTimer) {
          wsReconnectTimer = setTimeout(() => {
            wsReconnectTimer = null;
            connectWs();
          }, waitingForPhoneSlot ? 5000 : 2000);
        }
      };

      socket.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          const now = Date.now();

          if (msg.type === "PHONE_REJECTED") {
            phoneSessionAccepted = false;
            if (!waitingForPhoneSlot) log(msg.reason || "Máy chủ đang được một điện thoại khác sử dụng; thiết bị này sẽ tự thử lại.");
            waitingForPhoneSlot = true;
            connBadge.textContent = "Đang chờ điện thoại hiện tại";
            connBadge.className = "badge badge-offline";
            const cameraButton = document.getElementById("btnToggleCam");
            if (cameraButton) cameraButton.disabled = true;
            if (isStreaming) stopStreaming();
            return;
          } else if (msg.type === "PHONE_CONNECTED") {
            phoneSessionAccepted = true;
            waitingForPhoneSlot = false;
            connBadge.textContent = "Đã Kết Nối";
            connBadge.className = "badge badge-online";
            const cameraButton = document.getElementById("btnToggleCam");
            if (cameraButton) cameraButton.disabled = false;
            log("Điện thoại này đã được cấp phiên camera.");
            if (socket.readyState === WebSocket.OPEN) {
              socket.send(JSON.stringify({ type: "SET_MODE", mode: "auto" }));
              if (isStreaming) socket.send(JSON.stringify({ type: "CAMERA_STATUS", active: true }));
            }
            if (latestGpsPayload && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(latestGpsPayload));
            return;
          } else if (msg.type === "FALL_ALERT_ACK") {
            log(msg.accepted ? "Máy chủ đã nhận va chạm; đang xác minh SOS." : "Máy chủ đã nhận tín hiệu nhưng chưa đạt ngưỡng SOS.");
            return;
          } else if (msg.type === "SOS_ESCALATED" || msg.type === "SOS_ALERT") {
            playAudioEarcon("SOS_ALERT");
            if (navigator.vibrate) navigator.vibrate([250, 100, 250, 100, 450]);
            if (msg.text) speakPhoneVi(msg.text);
            return;
          } else if (msg.type === "MED_REMINDER" || msg.event === "MED_REMINDER") {
            const reminder = msg.voice_prompt || `Đến giờ uống thuốc ${msg.medicine_name || ""}`;
            log(`[NHẮC THUỐC] ${reminder}`);
            speakPhoneVi(reminder);
            if (navigator.vibrate) navigator.vibrate([100, 80, 100]);
          } else if (msg.type === "CURRENCY_ALERT") {
            if (now - lastCurrencyAnnounceTime > 2200) {
              lastCurrencyAnnounceTime = now;
              log(`[TIỀN] ${msg.text} (${msg.distance}m)`);
              playAudioEarcon('CURRENCY_FOUND');
              if (navigator.vibrate) navigator.vibrate([150, 60, 150]);
              speakPhoneVi(`Phát hiện ${msg.text}, cách ${msg.distance} mét`, { interruptListening: false });
            }
          } else if (msg.type === "MAP_COLLISION") {
            if (now - lastProximityAlertTime > 1800) {
              lastProximityAlertTime = now;
              speakPhoneVi(`Cảnh báo va chạm ${msg.label || "vật cản"}`, { interruptListening: false });
              if (navigator.vibrate) navigator.vibrate([180, 80, 180]);
            }
          } else if (msg.type === "PROXIMITY_ALERT") {
            if (now - lastProximityAlertTime > 1800) {
              lastProximityAlertTime = now;
              log(`[CẢNH BÁO] ${msg.text}`);
              playAudioEarcon('PROXIMITY_DANGER');
              if (navigator.vibrate) navigator.vibrate([200, 80, 200]);
              speakPhoneVi(msg.text, { interruptListening: false });
            }
          } else if (msg.type === "SEARCH_STARTED") {
            if (msg.search_id) activePhoneSearchId = msg.search_id;
            if (msg.target) showPhoneSearchUI(msg.target);
          } else if (msg.type === "SEARCH_CANCELLED") {
            if (msg.search_id) activePhoneSearchId = msg.search_id;
            stopPhoneSearchUI();
          } else if (msg.type === "OBJECT_FOUND" || msg.type === "SEARCH_STATUS") {
            if (!isSearchingObject || (msg.search_id && msg.search_id < activePhoneSearchId)) return;
            const guideBox = document.getElementById("searchGuideBox");
            if (guideBox) guideBox.style.display = "block";
            const targetBadge = document.getElementById("searchBadge");
            if (targetBadge && msg.target) targetBadge.textContent = msg.target;
            const titleEl = document.getElementById("searchTargetTitle");
            if (titleEl && msg.target) titleEl.textContent = "MỤC TIÊU: " + msg.target.toUpperCase();
            const arrowEl = document.getElementById("searchDirectionArrow");
            const distEl = document.getElementById("searchGuideDist");

            if (msg.direction === "left") {
              if (arrowEl) arrowEl.textContent = "QUAY SANG TRÁI";
            } else if (msg.direction === "right") {
              if (arrowEl) arrowEl.textContent = "QUAY SANG PHẢI";
            } else if (msg.direction === "straight") {
              if (arrowEl) arrowEl.textContent = "GIỮ CAMERA Ở GIỮA";
            } else {
              if (arrowEl) arrowEl.textContent = "ĐANG DÒ TÌM...";
            }

            if (distEl) {
              distEl.textContent = msg.status === "FOUND"
                ? "Đã nhận diện ổn định; kiểm tra bằng tay khi an toàn"
                : msg.status === "UNCERTAIN"
                  ? "Chưa chắc chắn; giữ camera yên để kiểm tra"
                  : "Chưa thấy vật; lia camera chậm để tìm";
            }

            const busy = voiceSpeechActive || isSpeakingTts || ttsPlaybackExpected || wakeWindowUntil > now;
            if (searchFeedback.shouldSpeak(msg, now, busy)) {
              log(`[TÌM ĐỒ] ${msg.text}`);
              if (msg.earcon) playSearchEarconThrottled(msg.earcon);
              // Tạm dừng phiên lắng nghe chỉ khi người dùng không đang nói.
              speakPhoneVi(msg.text);
            }
          }
        } catch (e) {
          // ignore binary frame feedbacks
        }
      };
    }

    connectWs();

    // 2. KHỞI TẠO ÂM THANH EARCON
    let audioCtx = null;
    function getAudioCtx() {
      if (!audioCtx) {
        const AudioContext = window.AudioContext || window.webkitAudioContext;
        audioCtx = new AudioContext();
      }
      if (audioCtx.state === 'suspended') {
        audioCtx.resume();
      }
      return audioCtx;
    }

    function playAudioEarcon(type) {
      try {
        const ctx = getAudioCtx();
        if (!ctx) return;
        const now = ctx.currentTime;

        if (type === 'SOS_ALERT') {
          playToneSequence([880, 660, 440], { waveform: "sawtooth", volume: 0.18 });
          return;
        }
        if (type === 'TURN_LEFT') {
          playToneSequence([740, 520], { volume: 0.15 });
          return;
        }
        if (type === 'TURN_RIGHT') {
          playToneSequence([520, 740], { volume: 0.15 });
          return;
        }
        if (type === 'SEARCH_STARTED') {
          playToneSequence([660, 880], { volume: 0.13 });
          return;
        }

        if (type === 'CURRENCY_FOUND') {
          // Âm ting đôi khi phát hiện tiền VNĐ
          [880, 1320].forEach((freq, idx) => {
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "sine";
            osc.frequency.setValueAtTime(freq, now + idx * 0.08);
            gain.gain.setValueAtTime(0.25, now + idx * 0.08);
            gain.gain.exponentialRampToValueAtTime(0.005, now + idx * 0.08 + 0.18);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(now + idx * 0.08);
            osc.stop(now + idx * 0.08 + 0.18);
          });
        } else if (type === 'PROXIMITY_DANGER') {
          // Âm cảnh báo nguy hiểm khi vật cản <= 1.2m
          [520, 650].forEach((freq, idx) => {
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "square";
            osc.frequency.setValueAtTime(freq, now + idx * 0.1);
            gain.gain.setValueAtTime(0.2, now + idx * 0.1);
            gain.gain.exponentialRampToValueAtTime(0.01, now + idx * 0.1 + 0.15);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(now + idx * 0.1);
            osc.stop(now + idx * 0.1 + 0.15);
          });
        } else if (type === 'CHIME_ARRIVED') {
          [1046.5, 1318.5, 1567.98].forEach((freq, idx) => {
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "triangle";
            osc.frequency.setValueAtTime(freq, now + idx * 0.09);
            gain.gain.setValueAtTime(0.25, now + idx * 0.09);
            gain.gain.exponentialRampToValueAtTime(0.005, now + idx * 0.09 + 0.25);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(now + idx * 0.09);
            osc.stop(now + idx * 0.09 + 0.25);
          });
        }
      } catch (e) {
        console.warn("Earcon error:", e);
      }
    }

    // 3. TRỢ LÝ GIỌNG NÓI TỰ ĐỘNG & LỌC ỒN (PROACTIVE VOICE)
    let isSearchingObject = false;
    let activePhoneSearchId = 0;
    let activeRecognition = null;
    let lastEarconTime = 0;

    let autoVoiceEnabled = true;
    let voiceNeedsGesture = false;
    let voiceRestartTimer = null;
    let voiceErrorStreak = 0;
    let wakeWindowUntil = 0;
    let lastVoiceCmdText = "";
    let lastVoiceCmdTs = 0;
    let isSpeakingTts = false;
    let ttsPlaybackExpected = false;
    let voiceStatusTimer = null;
    let ttsCooldownUntil = 0;
    let ttsFallbackTimer = null;
    let ttsGeneration = 0;
    let pendingWakeFollowup = false;
    let voiceIsListening = false;
    let companionModeUntil = 0;
    const searchFeedback = new SearchFeedback();
    let voiceSpeechActive = false;
    let pendingSearchTarget = null;

    const MIN_VOICE_CONFIDENCE = 0.45;
    const NOISE_FILLERS = new Set([
      "à", "ừ", "ờ", "um", "uh", "ơ", "ha", "hả", "hử", "alo", "a lô",
      "ok", "okay", "vâng", "dạ", "rồi", "thôi", "ủa", "gì", "nào"
    ]);
    const WAKE_WORDS = [
      "echo care", "echocare", "echo ơi", "này echo", "hey echo",
      "trợ lý ơi", "ê cô ơi"
    ];

    function setVoiceStatus(state, text) {
      const dot = document.getElementById("voiceDot");
      const label = document.getElementById("voiceStatusText");
      const pill = document.getElementById("voiceStatusPill");
      if (dot) dot.className = "voice-dot" + (state ? " " + state : "");
      if (pill) pill.classList.toggle("speaking", state === "speaking");
      if (pill) pill.classList.toggle("listening", state === "listening");
      if (pill) pill.classList.toggle("processing", state === "processing");
      if (label && text) label.textContent = text;
    }

    function playToneSequence(steps, { waveform = "sine", volume = 0.16 } = {}) {
      try {
        const ctx = getAudioCtx();
        if (!ctx) return;
        const base = ctx.currentTime + 0.015;
        for (const [index, freq] of steps.entries()) {
          const startAt = base + index * 0.12;
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = waveform;
          osc.frequency.setValueAtTime(freq, startAt);
          gain.gain.setValueAtTime(0.0001, startAt);
          gain.gain.linearRampToValueAtTime(volume, startAt + 0.018);
          gain.gain.exponentialRampToValueAtTime(0.0001, startAt + 0.105);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start(startAt);
          osc.stop(startAt + 0.115);
        }
      } catch (e) { /* Audio is an enhancement; visual/TTS feedback remains available. */ }
    }

    function setVoiceListeningStatus() {
      if (voiceStatusTimer) {
        clearTimeout(voiceStatusTimer);
        voiceStatusTimer = null;
      }
      setVoiceStatus("listening", wakeWindowUntil > Date.now()
        ? "Đang nghe tên đồ vật..."
        : 'Đang lắng nghe ("Echo ơi" hoặc "Tìm...")');
    }

    function playSearchEarconThrottled(type) {
      const now = performance.now();
      if (now - lastEarconTime < 1200) return;
      lastEarconTime = now;
      playAudioEarcon(type);
    }

    function showPhoneSearchUI(target) {
      isSearchingObject = true;
      searchFeedback.reset();
      document.getElementById("searchBadge").textContent = target;
      document.getElementById("searchGuideBox").style.display = "block";
      document.getElementById("searchTargetTitle").textContent = "MỤC TIÊU: " + target.toUpperCase();
      document.getElementById("searchDirectionArrow").textContent = "ĐANG QUÉT CAMERA...";
      document.getElementById("searchGuideDist").textContent = "Hãy lia nhẹ camera quanh phòng";
    }

    function stopPhoneSearchUI() {
      isSearchingObject = false;
      searchFeedback.reset();
      stopPhoneVoice();
      document.getElementById("searchBadge").textContent = "Sẵn sàng";
      document.getElementById("searchGuideBox").style.display = "none";
    }

    function cleanObjectPhrase(phrase) {
      let s = (phrase || "").trim();
      let prev;
      do {
        prev = s;
        s = s.replace(/^(?:giúp tôi|giùm tôi|cho tôi|cho mình|giúp|giùm|tôi|mình|ơi|này|cái|chiếc|một)\s+/gi, "");
        s = s.replace(/\s+(?:ở đâu rồi|ở đâu|đâu rồi|đâu mất rồi|giúp tôi|giùm tôi|cho tôi|cho mình|giúp|giùm|với|nhé|nha|đi|nào|không)$/gi, "");
      } while (s !== prev);
      return s.trim();
    }

    function parseVoiceCommand(rawTranscript, wakeOpen) {
      const normalized = (rawTranscript || "")
        .toLowerCase()
        .replace(/[.,!?…]+$/g, "")
        .replace(/\s+/g, " ")
        .trim();

      if (!normalized || normalized.length < 2 || NOISE_FILLERS.has(normalized)) {
        return { type: "IGNORE", reason: "noise" };
      }

      let hasWakeWord = false;
      let body = normalized;
      for (const wake of WAKE_WORDS) {
        if (body === wake) {
          return { type: "WAKE_ONLY" };
        }
        if (body.startsWith(wake + " ")) {
          hasWakeWord = true;
          body = body.slice(wake.length).trim();
          break;
        }
      }

      body = body.replace(/^(?:ơi|này|nhé|nha)\s+/, "").trim();
      if (!body || NOISE_FILLERS.has(body)) {
        return hasWakeWord ? { type: "WAKE_ONLY" } : { type: "IGNORE", reason: "empty" };
      }

      if (/^(?:hủy tìm kiếm|hủy tìm|dừng tìm kiếm|dừng tìm|ngừng tìm|tắt tìm kiếm|thôi không tìm|không tìm nữa|hủy|xong rồi|tìm thấy rồi|bỏ qua)$/.test(body)) {
        return (hasWakeWord || wakeOpen || isSearchingObject)
          ? { type: "CANCEL_SEARCH" } : { type: "IGNORE", reason: "no_wake_word" };
      }

      if (/^(?:bật camera|mở camera|bật cam|mở cam|bật máy ảnh|quét camera)$/.test(body)) {
        return (hasWakeWord || wakeOpen)
          ? { type: "START_CAMERA" } : { type: "IGNORE", reason: "no_wake_word" };
      }

      if (/^(?:tắt camera|dừng camera|ngừng camera|tắt cam|dừng cam)$/.test(body)) {
        return (hasWakeWord || wakeOpen)
          ? { type: "STOP_CAMERA" } : { type: "IGNORE", reason: "no_wake_word" };
      }

      if (/^(?:đọc báo(?: hôm nay)?(?: cho tôi)?|đọc tin(?: tức)?|tin tức|tin mới nhất|bản tin mới nhất)$/.test(body)) {
        return { type: "READ_NEWS" };
      }

      if (/^(?:hát(?:\s+(?:cho tôi|cho mình))?(?:\s+(?:một|1))?(?:\s+bài(?: hát)?)?|hát lên|ca (?:một|1) bài)(?: đi| nhé| nha)?$/.test(body)) {
        return { type: "SING" };
      }

      if (/^(?:tâm sự(?: với (?:tôi|mình))?|nói chuyện|trò chuyện|nói chuyện với tôi|kể chuyện)$/.test(body)) {
        return { type: "COMPANION_START" };
      }

      const searchPrefixMatch = body.match(/^(?:tìm kiếm|tìm giúp|tìm giùm|tìm cho tôi|tìm cho mình|tìm|kiếm giúp|kiếm giùm|kiếm cho tôi|kiếm|chỉ đường tới|dẫn đường tới|hướng dẫn tìm)\s+(.+)$/);
      if (searchPrefixMatch) {
        const target = cleanObjectPhrase(searchPrefixMatch[1]);
        if (target.length >= 2 && !NOISE_FILLERS.has(target)) {
          return { type: "SEARCH", target };
        }
      }

      if (hasWakeWord || wakeOpen) {
        const conversationalSearch = body.match(/^(?:có thấy|xem|lấy giúp|lấy giùm)\s+(.+)$/);
        if (conversationalSearch) {
          const target = cleanObjectPhrase(conversationalSearch[1]);
          if (target.length >= 2 && !NOISE_FILLERS.has(target)) return { type: "SEARCH", target };
        }
      }

      const whereSuffixMatch = body.match(/^(.+?)\s+(?:ở đâu rồi|ở đâu|đâu rồi|đâu mất rồi)$/);
      if (whereSuffixMatch) {
        const target = cleanObjectPhrase(whereSuffixMatch[1]);
        if (target.length >= 2 && !NOISE_FILLERS.has(target)) {
          return { type: "SEARCH", target };
        }
      }

      if (companionModeUntil > Date.now()) return { type: "COMPANION_REPLY", text: body };

      if (hasWakeWord || wakeOpen) {
        const target = cleanObjectPhrase(body);
        if (target.length >= 2 && !NOISE_FILLERS.has(target)) {
          return { type: "SEARCH", target };
        }
      }

      return { type: "IGNORE", reason: "no_keyword" };
    }

    async function readLatestNews() {
      if (isSearchingObject) cancelSearchByVoiceOrButton();
      setVoiceStatus("processing", "Đang lấy tin mới...");
      try {
        const response = await fetch("/api/v1/news/latest?limit=3", { cache: "no-store" });
        const data = await response.json();
        if (!response.ok || !Array.isArray(data.items) || !data.items.length) {
          throw new Error(data.detail || "Không có bản tin mới.");
        }
        companionModeUntil = Date.now() + 60_000;
        const stories = data.items.map((item, index) =>
          `${index + 1}. ${item.title}${item.summary ? `. ${item.summary}` : ""}`
        );
        const announcement = `Tin từ ${data.source || "VnExpress RSS"}. ${stories.join(". ")}. Muốn nghe tiếp thì cứ nói nhé.`;
        log(`[ĐỌC BÁO] ${data.items.map((item) => item.title).join(" · ")}`);
        speakPhoneVi(announcement, { rate: 0.94 });
      } catch (error) {
        log(`[ĐỌC BÁO] ${error.message}`);
        speakPhoneVi("Mình chưa lấy được tin mới lúc này. Bạn thử lại sau nhé.");
      }
    }

    function startCompanionMode() {
      if (isSearchingObject) cancelSearchByVoiceOrButton();
      companionModeUntil = Date.now() + 60_000;
      speakPhoneVi("Mình ở đây nghe bạn. Hôm nay bạn muốn kể mình nghe chuyện gì?");
    }

    function answerCompanion(text) {
      companionModeUntil = Date.now() + 60_000;
      const message = (text || "").toLowerCase();
      let answer = "Mình đang nghe bạn. Bạn muốn kể thêm điều gì khiến bạn nghĩ nhiều hôm nay?";
      if (/buồn|cô đơn|mệt mỏi|lo lắng|sợ hãi|thất vọng/.test(message)) {
        answer = "Nghe như hôm nay bạn đang có điều nặng lòng. Mình ở đây nghe bạn; chuyện gì làm bạn cảm thấy như vậy?";
      } else if (/vui|hạnh phúc|tuyệt|phấn khởi|may mắn/.test(message)) {
        answer = "Nghe vui quá. Điều gì hôm nay làm bạn vui nhất? Kể mình nghe thêm nhé.";
      } else if (/không biết|chẳng biết|không rõ/.test(message)) {
        answer = "Không sao cả, mình có thể ngồi nghe cùng bạn. Gần đây điều gì thường xuất hiện trong suy nghĩ của bạn?";
      }
      log(`[TÂM SỰ] ${text}`);
      speakPhoneVi(answer);
    }

    function playSungMelody() {
      try {
        const ctx = getAudioCtx();
        const notes = [523, 659, 784, 659, 587, 698, 784, 659, 523, 587, 659, 784, 698, 659, 587, 523];
        const start = ctx.currentTime + 0.08;
        notes.forEach((frequency, index) => {
          const at = start + index * 0.34;
          const oscillator = ctx.createOscillator();
          const gain = ctx.createGain();
          oscillator.type = "triangle";
          oscillator.frequency.setValueAtTime(frequency, at);
          gain.gain.setValueAtTime(0.0001, at);
          gain.gain.linearRampToValueAtTime(0.035, at + 0.04);
          gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.29);
          oscillator.connect(gain);
          gain.connect(ctx.destination);
          oscillator.start(at);
          oscillator.stop(at + 0.3);
        });
      } catch (error) {
        console.warn("Song accompaniment unavailable:", error);
      }
    }

    function singOriginalVerse() {
      if (isSearchingObject) cancelSearchByVoiceOrButton();
      companionModeUntil = Date.now() + 60_000;
      const verse = "Gió đưa mây qua hiên nhà, nắng hong dịu những ngày xa.\nMình đi chậm giữa đời thường, có nhau là thấy con đường sáng hơn.";
      // Browser TTS cannot sing a tune, so pair original lyrics with a soft generated melody.
      playSungMelody();
      speakPhoneVi(`Mình gửi bạn mấy câu hát tự sáng tác nhé. ${verse}`, { rate: 0.82, pitch: 1.2 });
    }

    function startSearch(target) {
      if (!target || !target.trim()) return;
      if (!phoneSessionAccepted || !ws || ws.readyState !== WebSocket.OPEN) {
        pendingSearchTarget = null;
        speakPhoneVi("Chưa kết nối máy chủ. Vui lòng thử lại sau.");
        return;
      }
      if (!isStreaming) {
        pendingSearchTarget = target.trim();
        log("Đang mở camera trước khi tìm đồ vật.");
        if (!cameraStartInProgress) document.getElementById("btnToggleCam")?.click();
        return;
      }
      activePhoneSearchId++;
      // A fresh user command completes the wake-word follow-up, so later TTS must not reopen that old window.
      pendingWakeFollowup = false;
      wakeWindowUntil = 0;
      showPhoneSearchUI(target.trim());
      playAudioEarcon("SEARCH_STARTED");
      log(`Bắt đầu tìm kiếm: "${target.trim()}"`);
      ws.send(JSON.stringify({ type: "VOICE_SEARCH_OBJECT", target: target.trim(), search_id: activePhoneSearchId }));
      speakPhoneVi(`Bắt đầu tìm ${target.trim()}`);
    }

    function cancelSearchByVoiceOrButton() {
      stopPhoneSearchUI();
      log("Đã hủy tìm kiếm đồ vật.");
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "CANCEL_SEARCH" }));
      }
    }

    document.getElementById("btnCancelSearch")?.addEventListener("click", () => {
      cancelSearchByVoiceOrButton();
    });

    function scheduleVoiceRestart(delayMs = 300) {
      if (!autoVoiceEnabled || voiceNeedsGesture || document.visibilityState === "hidden") return;
      if (voiceRestartTimer) clearTimeout(voiceRestartTimer);
      voiceRestartTimer = setTimeout(() => {
        voiceRestartTimer = null;
        startAutoVoiceListener();
      }, delayMs);
    }

    function pauseVoiceForTts() {
      if (voiceRestartTimer) {
        clearTimeout(voiceRestartTimer);
        voiceRestartTimer = null;
      }
      if (activeRecognition) {
        const previous = activeRecognition;
        activeRecognition = null;
        voiceIsListening = false;
        voiceSpeechActive = false;
        try { previous.abort(); } catch (e) {}
      }
      setVoiceStatus("speaking", "Đang phát phản hồi bằng giọng nói...");
    }

    function startAutoVoiceListener() {
      if (!autoVoiceEnabled || isSpeakingTts || document.visibilityState === "hidden") return;
      if (Date.now() < ttsCooldownUntil) {
        scheduleVoiceRestart(Math.max(150, ttsCooldownUntil - Date.now() + 50));
        return;
      }

      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRecognition) {
        autoVoiceEnabled = false;
        setVoiceStatus("error", "Trình duyệt chưa hỗ trợ nhận diện giọng nói");
        log("Trình duyệt không hỗ trợ SpeechRecognition tự động.");
        return;
      }

      if (activeRecognition) return;

      try {
        const recognition = new SpeechRecognition();
        activeRecognition = recognition;
        recognition.lang = 'vi-VN';
        recognition.continuous = false;
        recognition.interimResults = false;
        recognition.maxAlternatives = 2;

        recognition.onstart = () => {
          if (activeRecognition !== recognition) return;
          voiceIsListening = true;
          voiceNeedsGesture = false;
          voiceErrorStreak = 0;
          if (isSpeakingTts) {
            setVoiceStatus("speaking", "Đang phát phản hồi bằng giọng nói...");
            return;
          }
          setVoiceListeningStatus();
        };

        recognition.onspeechstart = () => {
          if (activeRecognition === recognition) { voiceSpeechActive = true; setVoiceStatus("processing", "Đang ghi nhận giọng nói..."); }
        };
        recognition.onspeechend = () => {
          if (activeRecognition === recognition) setVoiceStatus("processing", "Đang xử lý giọng nói...");
        };

        recognition.onresult = (event) => {
          if (activeRecognition !== recognition) return;
          voiceSpeechActive = false;
          setVoiceListeningStatus();
          if (isSpeakingTts || Date.now() < ttsCooldownUntil) return;
          const res = event.results && event.results[0] && event.results[0][0];
          if (!res || !res.transcript) return;

          const confidence = typeof res.confidence === "number" ? res.confidence : 0;
          if (confidence > 0 && confidence < MIN_VOICE_CONFIDENCE) {
            log(`[Lọc ồn] Bỏ qua âm thanh độ tin cậy thấp (${(confidence * 100).toFixed(0)}%): "${res.transcript}"`);
            return;
          }

          const transcript = res.transcript.trim();
          const now = Date.now();
          if (transcript.toLowerCase() === lastVoiceCmdText && (now - lastVoiceCmdTs) < 2500) {
            return;
          }

          const cmd = parseVoiceCommand(transcript, now < wakeWindowUntil);
          if (cmd.type === "IGNORE") {
            log(`[Lọc ồn] Bỏ qua câu ngoài lệnh: "${transcript}"`);
            return;
          }

          lastVoiceCmdText = transcript.toLowerCase();
          lastVoiceCmdTs = now;
          log(`[Giọng nói] "${transcript}"`);

          if (cmd.type === "WAKE_ONLY") {
            wakeWindowUntil = Date.now() + 8000;
            pendingWakeFollowup = true;
            speakPhoneVi("Tôi đang nghe, bạn cần tìm gì?");
          } else if (cmd.type === "SEARCH") {
            wakeWindowUntil = 0;
            startSearch(cmd.target);
          } else if (cmd.type === "CANCEL_SEARCH") {
            wakeWindowUntil = 0;
            cancelSearchByVoiceOrButton();
            speakPhoneVi("Đã hủy tìm kiếm");
          } else if (cmd.type === "START_CAMERA") {
            if (!isStreaming) document.getElementById("btnToggleCam")?.click();
          } else if (cmd.type === "STOP_CAMERA") {
            if (isStreaming) stopStreaming();
          } else if (cmd.type === "READ_NEWS") {
            readLatestNews();
          } else if (cmd.type === "SING") {
            singOriginalVerse();
          } else if (cmd.type === "COMPANION_START") {
            startCompanionMode();
          } else if (cmd.type === "COMPANION_REPLY") {
            answerCompanion(cmd.text);
          }
        };

        recognition.onerror = (event) => {
          if (activeRecognition !== recognition) return;
          activeRecognition = null;
          voiceIsListening = false;
          voiceSpeechActive = false;
          const errCode = event && event.error ? event.error : "unknown";
          if (errCode === "no-speech") {
            setVoiceStatus("listening", "Chưa nghe rõ, đang mở lại micro...");
            scheduleVoiceRestart(700);
            return;
          }
          if (errCode === "aborted") {
            if (!isSpeakingTts) scheduleVoiceRestart(500);
            return;
          }
          if (errCode === "not-allowed" || errCode === "service-not-allowed") {
            voiceNeedsGesture = true;
            setVoiceStatus("paused", "Chạm màn hình để cấp quyền Micro tự động");
            log("Trình duyệt cần thao tác chạm đầu tiên để bật Micro tự động.");
            return;
          }
          voiceErrorStreak++;
          const backoff = Math.min(4000, 400 * Math.pow(2, voiceErrorStreak - 1));
          setVoiceStatus("error", `Micro tạm gián đoạn (${errCode}), đang thử lại...`);
          scheduleVoiceRestart(backoff);
        };

        recognition.onend = () => {
          if (activeRecognition !== recognition) return;
          activeRecognition = null;
          voiceIsListening = false;
          voiceSpeechActive = false;
          if (isSpeakingTts || ttsPlaybackExpected) return;
          if (autoVoiceEnabled && !isSpeakingTts && !voiceNeedsGesture && !voiceRestartTimer) {
            setVoiceStatus("listening", "Đang kết nối lại micro...");
            scheduleVoiceRestart(250);
          }
        };

        recognition.start();
      } catch (e) {
        activeRecognition = null;
        voiceNeedsGesture = true;
        setVoiceStatus("paused", "Chạm màn hình để kích hoạt Micro tự động");
      }
    }

    // 4. BỘ PHÁT GIỌNG NÓI TIẾNG VIỆT (KÈM CHỐNG VỌNG ECHO CHO MICRO)
    function finishTtsSpeaking(generation) {
      if (generation !== ttsGeneration) return;
      if (ttsFallbackTimer) {
        clearTimeout(ttsFallbackTimer);
        ttsFallbackTimer = null;
      }
      isSpeakingTts = false;
      ttsPlaybackExpected = false;
      ttsCooldownUntil = Date.now() + 500;
      if (pendingWakeFollowup) {
        wakeWindowUntil = Date.now() + 8000;
        pendingWakeFollowup = false;
      }
      if (flushQueuedSearchFeedback()) return;
      if (autoVoiceEnabled && !voiceNeedsGesture && document.visibilityState !== "hidden") {
        setVoiceStatus("listening", "Đang bật lại micro...");
      }
      scheduleVoiceRestart(550);
    }

    function flushQueuedSearchFeedback() {
      if (!isSearchingObject) return false;
      const message = searchFeedback.takePending(Date.now());
      if (!message) return false;
      log(`[TÌM ĐỒ] ${message.text}`);
      if (message.earcon) playSearchEarconThrottled(message.earcon);
      speakPhoneVi(message.text);
      return true;
    }

    function stopPhoneVoice() {
      ttsGeneration++;
      ttsPlaybackExpected = false;
      if (voiceStatusTimer) {
        clearTimeout(voiceStatusTimer);
        voiceStatusTimer = null;
      }
      pendingWakeFollowup = false;
      wakeWindowUntil = 0;
      try {
        if ('speechSynthesis' in window) window.speechSynthesis.cancel();
      } catch (e) {}
      if (isSpeakingTts) finishTtsSpeaking(ttsGeneration);
    }

    function speakPhoneVi(text, { interruptListening = true, rate = 1.05, pitch = 1.0 } = {}) {
      if (!text || !text.trim()) return;
      // Repeated camera guidance must not abort an active voice command.
      if (!interruptListening && (activeRecognition || wakeWindowUntil > Date.now())) return;
      if (voiceStatusTimer) {
        clearTimeout(voiceStatusTimer);
        voiceStatusTimer = null;
      }
      try { getAudioCtx(); } catch (e) { /* TTS vẫn có thể chạy khi Web Audio không khả dụng. */ }
      if ('speechSynthesis' in window) {
        const generation = ++ttsGeneration;
        ttsPlaybackExpected = true;
        try { window.speechSynthesis.cancel(); } catch (e) {}
        isSpeakingTts = true;
        pauseVoiceForTts();
        const u = new SpeechSynthesisUtterance(text);
        u.lang = 'vi-VN';
        u.rate = rate;
        u.pitch = pitch;
        u.onend = () => finishTtsSpeaking(generation);
        u.onerror = () => finishTtsSpeaking(generation);
        const estMs = Math.max(1800, Math.min(90000, text.length * 90 / Math.max(0.5, rate)));
        if (ttsFallbackTimer) clearTimeout(ttsFallbackTimer);
        ttsFallbackTimer = setTimeout(() => {
          if (isSpeakingTts) finishTtsSpeaking(generation);
        }, estMs);
        try {
          window.speechSynthesis.speak(u);
        } catch (e) {
          finishTtsSpeaking(generation);
        }
      } else {
        ttsPlaybackExpected = false;
        setVoiceStatus("listening", "Đang lắng nghe micro...");
        scheduleVoiceRestart(300);
      }
    }

    // 5. KHỞI TẠO CAMERA & STREAMING KHÔNG LAG (ADAPTIVE FRAME DISPATCH)
    const video = document.getElementById("phoneVideo");
    const canvas = document.getElementById("captureCanvas");
    const ctx = canvas.getContext("2d", { alpha: false });
    const btnToggleCam = document.getElementById("btnToggleCam");
    const streamFpsEl = document.getElementById("streamFps");
    const cameraStateEl = document.getElementById("cameraState");
    const cameraAccessNotice = document.getElementById("cameraAccessNotice");

    function getCameraAccessIssue() {
      if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function") return "";
      const hostname = typeof window !== "undefined" && window.location ? window.location.hostname : "";
      const secureHost = ["localhost", "127.0.0.1", "::1"].includes(hostname);
      return secureHost
        ? "Trình duyệt này không hỗ trợ mở camera. Hãy thử Safari hoặc Chrome mới hơn."
        : "Trình duyệt chặn camera trên HTTP ở địa chỉ mạng. Mở bằng HTTPS hoặc localhost trên cùng thiết bị.";
    }

    const initialCameraIssue = getCameraAccessIssue();
    if (initialCameraIssue) {
      cameraAccessNotice.textContent = initialCameraIssue;
      cameraAccessNotice.hidden = false;
      cameraStateEl.textContent = "Cần HTTPS để mở Camera";
      log(initialCameraIssue);
    }

    let isStreaming = false;
    let cameraStartInProgress = false;
    let isSendingFrame = false;
    let streamTimer = null;
    let streamGeneration = 0;
    let frameCount = 0;
    let lastFpsTs = performance.now();

    btnToggleCam.addEventListener("click", async () => {
      getAudioCtx();
      startSensors(true);
      if (voiceNeedsGesture || (autoVoiceEnabled && !activeRecognition && !isSpeakingTts)) {
        voiceNeedsGesture = false;
        startAutoVoiceListener();
      }
      if (!isStreaming) {
        if (cameraStartInProgress) return;
        cameraStartInProgress = true;
        btnToggleCam.disabled = true;
        try {
          const mediaDevices = navigator.mediaDevices;
          if (!mediaDevices || typeof mediaDevices.getUserMedia !== "function") {
            const cameraIssue = getCameraAccessIssue();
            cameraStateEl.textContent = "Cần HTTPS để mở Camera";
            log(cameraIssue);
            alert(cameraIssue);
            return;
          }
          const stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: "environment" },
              width: { ideal: 640 },
              height: { ideal: 480 },
            },
            audio: false
          });
          video.srcObject = stream;
          await video.play();
          stream.getVideoTracks().forEach((track) => {
            track.addEventListener("ended", () => {
              if (isStreaming) stopStreaming();
            }, { once: true });
          });
          isStreaming = true;
          if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "CAMERA_STATUS", active: true }));
          btnToggleCam.textContent = "Dừng Camera";
          btnToggleCam.style.borderColor = "#94a3b8";
          cameraStateEl.textContent = "Đang Chạy";
          log("Camera điện thoại đã bật thành công.");
          speakPhoneVi("Camera đã bật");
          startAdaptiveStreaming();
          if (pendingSearchTarget) {
            const target = pendingSearchTarget;
            pendingSearchTarget = null;
            startSearch(target);
          }
        } catch (err) {
          pendingSearchTarget = null;
          if (video.srcObject) {
            video.srcObject.getTracks().forEach((track) => track.stop());
            video.srcObject = null;
          }
          isStreaming = false;
          log("Lỗi quyền Camera: " + err.message);
          alert("Không thể mở Camera: " + err.message);
        } finally {
          cameraStartInProgress = false;
          btnToggleCam.disabled = waitingForPhoneSlot;
        }
      } else {
        stopStreaming();
      }
    });

    function stopStreaming() {
      if (isSearchingObject) cancelSearchByVoiceOrButton();
      pendingSearchTarget = null;
      streamGeneration++;
      if (streamTimer) clearTimeout(streamTimer);
      streamTimer = null;
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "CAMERA_STATUS", active: false }));
      if (video.srcObject) {
        video.srcObject.getTracks().forEach(t => t.stop());
        video.srcObject = null;
      }
      isStreaming = false;
      isSendingFrame = false;
      btnToggleCam.textContent = "Bật Camera";
      btnToggleCam.style.borderColor = "#334155";
      cameraStateEl.textContent = "Đã Tắt";
      streamFpsEl.textContent = "FPS: 0";
      log("Camera điện thoại đã dừng.");
      speakPhoneVi("Camera đã dừng");
    }

    // VÒNG LẶP GỬI FRAME THÍCH ỨNG: KHÔNG BAO GIỜ BỊ DỒN TOA BUFFER
    function startAdaptiveStreaming() {
      const generation = ++streamGeneration;
      isSendingFrame = false;
      function sendFrame() {
        if (generation !== streamGeneration || !isStreaming) return;
        if (!isStreaming || !video.videoWidth || !ws || ws.readyState !== WebSocket.OPEN) {
          streamTimer = setTimeout(sendFrame, 100);
          return;
        }

        // Nếu frame trước đang nén/gửi hoặc socket buffer vượt 64KB -> Bỏ qua frame để chống lag
        if (isSendingFrame || (ws.bufferedAmount && ws.bufferedAmount > 65536)) {
          streamTimer = setTimeout(sendFrame, 40);
          return;
        }

        isSendingFrame = true;

        // GIỮ NGUYÊN TỈ LỆ KHÔNG GIAN CỦA CAMERA (CHỐNG BÓP MÉO TỜ TIỀN)
        const vW = video.videoWidth;
        const vH = video.videoHeight;
        const maxSide = 400;
        const scale = maxSide / Math.max(vW, vH);
        const frameWidth = Math.max(1, Math.round(vW * scale));
        const frameHeight = Math.max(1, Math.round(vH * scale));
        if (canvas.width !== frameWidth) canvas.width = frameWidth;
        if (canvas.height !== frameHeight) canvas.height = frameHeight;

        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        canvas.toBlob((blob) => {
          try {
            if (generation !== streamGeneration || !isStreaming) return;
            if (blob && ws && ws.readyState === WebSocket.OPEN) {
              ws.send(blob);
              frameCount++;
              const now = performance.now();
              if (now - lastFpsTs >= 1000) {
                streamFpsEl.textContent = `FPS: ${frameCount}`;
                frameCount = 0;
                lastFpsTs = now;
              }
            }
          } finally {
            if (generation === streamGeneration) {
              isSendingFrame = false;
              // Giữ tối đa khoảng 6 FPS; bỏ khung cũ khi mạng hoặc AI đang bận.
              if (isStreaming) streamTimer = setTimeout(sendFrame, 160);
            }
          }
        }, "image/jpeg", 0.65);
      }

      sendFrame();
    }

    // 6. THU THẬP CẢM BIẾN PHẦN CỨNG THẬT (Gia tốc, Góc nghiêng, Bước chân thích ứng)
    let totalSteps = 0;
    let lastFallAlertTime = 0;
    let curPitch = 0, curRoll = 0, curHeading = null;
    let curAx = 0, curAy = 9.81, curAz = 0, curMag = 9.81;

    const stepDetector = new PhoneStepDetector();
    let sensorEventCount = 0;
    let lastSensorFpsTs = performance.now();
    let sensorFps = 0;
    let isSensorsListening = false;

    function sendTelemetryNow() {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
          type: "TELEMETRY",
          source: "REAL_HARDWARE_SENSOR",
          steps: totalSteps,
          accel: { x: curAx, y: curAy, z: curAz, mag: curMag },
          orientation: { pitch: curPitch, roll: curRoll, heading: curHeading },
          timestamp: Date.now() / 1000.0,
        }));
      }
    }

    function incrementStep() {
      document.getElementById("valSteps").textContent = totalSteps;
      if (navigator.vibrate) {
        try { navigator.vibrate(30); } catch (e) {}
      }
      sendTelemetryNow();
    }

    document.getElementById("btnTestStep")?.addEventListener("click", (e) => {
      e.stopPropagation();
      totalSteps++;
      incrementStep();
      log(`Bấm test +1 bước: tổng ${totalSteps}`);
    });

    function startSensors(userClicked = false) {
      if (userClicked && typeof DeviceMotionEvent !== "undefined" && typeof DeviceMotionEvent.requestPermission === "function") {
        DeviceMotionEvent.requestPermission().then(state => {
          if (state === "granted") {
            _bindSensorEvents();
            log("Đã cấp quyền cảm biến chuyển động thành công.");
          } else {
            log("Trình duyệt từ chối quyền cảm biến chuyển động.");
          }
        }).catch(err => {
          log("Lỗi xin quyền cảm biến: " + err.message);
          _bindSensorEvents();
        });
      } else {
        _bindSensorEvents();
      }
    }

    function _bindSensorEvents() {
      if (isSensorsListening) return;
      isSensorsListening = true;

      window.addEventListener("devicemotion", (e) => {
        sensorEventCount++;
        const acc = e.accelerationIncludingGravity || e.acceleration;
        if (!acc) return;
        curAx = Number.isFinite(acc.x) ? acc.x : 0;
        curAy = Number.isFinite(acc.y) ? acc.y : 0;
        curAz = Number.isFinite(acc.z) ? acc.z : 0;
        curMag = Math.sqrt(curAx * curAx + curAy * curAy + curAz * curAz);

        document.getElementById("valAccel").textContent = `${curMag.toFixed(1)} m/s²`;
        document.getElementById("valAccelAxes").textContent = `x:${curAx.toFixed(1)} y:${curAy.toFixed(1)} z:${curAz.toFixed(1)}`;

        const now = Date.now();
        // Chỉ dùng độ lớn gia tốc gồm trọng lực: xoay máy không tạo bước giả
        // như lấy độ lớn gia tốc tuyến tính theo mọi hướng.
        if (e.accelerationIncludingGravity) {
          const newSteps = stepDetector.update(curMag, now);
          if (newSteps) {
            totalSteps += newSteps;
            incrementStep();
          }
        }

        // Phát hiện va chạm / ngã mạnh (> 25.0 m/s2)
        if (curMag > 25.0 && (now - lastFallAlertTime) >= 1500) {
          lastFallAlertTime = now;
          document.getElementById("fallAlertBanner").style.display = "block";
          playAudioEarcon('PROXIMITY_DANGER');
          if (phoneSessionAccepted && ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "FALL_ALERT", impact: curMag, accel: { x: curAx, y: curAy, z: curAz, mag: curMag }, timestamp: now / 1000.0 }));
            speakPhoneVi("Phát hiện chấn động mạnh. Đang chờ máy chủ xác nhận.");
          } else {
            log("Va chạm được phát hiện nhưng mất kết nối máy chủ; chưa gửi SOS.");
            speakPhoneVi("Phát hiện chấn động mạnh nhưng chưa kết nối máy chủ.");
          }
          setTimeout(() => { document.getElementById("fallAlertBanner").style.display = "none"; }, 4000);
        }
      }, true);

      function updateOrientation(e) {
        curPitch = e.beta || 0;
        curRoll = e.gamma || 0;
        const heading = Number.isFinite(e.webkitCompassHeading) && e.webkitCompassHeading >= 0
          ? e.webkitCompassHeading
          : e.absolute && Number.isFinite(e.alpha) ? -e.alpha : null;
        if (heading !== null) curHeading = ((heading % 360) + 360) % 360;
        document.getElementById("valOrientation").textContent = `${curPitch.toFixed(0)}°`;
        document.getElementById("valRoll").textContent = `Roll: ${curRoll.toFixed(0)}° | H: ${curHeading === null ? "—" : curHeading.toFixed(0) + "°"}`;
      }
      window.addEventListener("deviceorientation", updateOrientation, true);
      window.addEventListener("deviceorientationabsolute", updateOrientation, true);

      log("Cảm biến phần cứng gia tốc & góc nghiêng đã kích hoạt.");
    }

    // Tự động kích hoạt khi có tương tác đầu tiên trên trang (click/touch)
    window.addEventListener("pointerdown", () => {
      getAudioCtx();
      if (!isSensorsListening) startSensors(true);
      if (autoVoiceEnabled && !activeRecognition && !isSpeakingTts) {
        voiceNeedsGesture = false;
        startAutoVoiceListener();
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") {
        if (voiceRestartTimer) clearTimeout(voiceRestartTimer);
        voiceRestartTimer = null;
        if (activeRecognition) {
          const previous = activeRecognition;
          activeRecognition = null;
          voiceIsListening = false;
          try { previous.abort(); } catch (e) {}
        }
      } else if (autoVoiceEnabled && !voiceNeedsGesture) {
        scheduleVoiceRestart(300);
      }
    });

    // Khởi động cảm biến nền
    try {
      if (typeof window !== "undefined" && "ondevicemotion" in window) {
        startSensors(false);
      }
    } catch (e) {}

    // Đo tần số cảm biến và hiển thị trạng thái thực
    setInterval(() => {
      const now = performance.now();
      const dt = (now - lastSensorFpsTs) / 1000;
      sensorFps = Math.round(sensorEventCount / Math.max(0.1, dt));
      sensorEventCount = 0;
      lastSensorFpsTs = now;

      const cadenceEl = document.getElementById("valCadence");
      if (cadenceEl) {
        if (sensorFps > 0) {
          cadenceEl.textContent = `Cảm biến: Đang chạy (${sensorFps} Hz)`;
          cadenceEl.style.color = "#38bdf8";
        } else {
          cadenceEl.textContent = `Cảm biến: Chưa nhận tín hiệu`;
          cadenceEl.style.color = "#94a3b8";
        }
      }
    }, 1000);

    // Gửi telemetry 4Hz; bước chân vẫn được gửi ngay khi phát hiện.
    setInterval(() => {
      sendTelemetryNow();
    }, 250);

    // 7. Theo dõi GPS thật liên tục khi trang được mở và quyền vị trí được cấp.
    function startRealGpsTracking() {
      const gpsEl = document.getElementById("valGps");
      const gpsSubEl = document.getElementById("valGpsSub");
      if (typeof window !== "undefined" && window.isSecureContext === false) {
        gpsSubEl.textContent = "GPS trên trình duyệt cần HTTPS hoặc localhost";
        log("Không thể theo dõi GPS qua HTTP LAN; mở bằng HTTPS để cấp quyền vị trí.");
        return;
      }
      if (!navigator.geolocation || typeof navigator.geolocation.watchPosition !== "function") {
        gpsSubEl.textContent = "Trình duyệt chưa hỗ trợ GPS hoặc cần HTTPS";
        log("Không thể theo dõi GPS: trình duyệt không cung cấp Geolocation trong ngữ cảnh hiện tại.");
        return;
      }

      gpsSubEl.textContent = "Đang chờ quyền vị trí và tín hiệu GPS...";
      navigator.geolocation.watchPosition(
        (pos) => {
          const lat = pos.coords.latitude;
          const lng = pos.coords.longitude;
          const acc = pos.coords.accuracy;
          gpsEl.textContent = `${lat.toFixed(4)}, ${lng.toFixed(4)}`;
          gpsSubEl.textContent = `Đang theo dõi • Sai số ±${acc.toFixed(0)}m`;
          log(`GPS cập nhật: ${lat.toFixed(5)}, ${lng.toFixed(5)} (±${acc.toFixed(0)}m)`);
          latestGpsPayload = { type: "GPS", lat, lng, accuracy: acc };
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify(latestGpsPayload));
          }
        },
        (err) => {
          const secureContext = typeof window === "undefined" || window.isSecureContext !== false;
          const message = !secureContext
            ? "GPS trên trình duyệt cần HTTPS hoặc localhost."
            : err.code === 1
              ? "Quyền vị trí bị từ chối. Hãy bật Location cho trang này."
              : `Chưa lấy được GPS: ${err.message}`;
          gpsSubEl.textContent = message;
          log(message);
        },
        { enableHighAccuracy: true, timeout: 20000, maximumAge: 2000 }
      );
      log("Đã bật tự động theo dõi vị trí; cấp quyền Location nếu trình duyệt hỏi.");
    }

    startRealGpsTracking();
    startAutoVoiceListener();
