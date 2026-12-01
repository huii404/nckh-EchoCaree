(() => {
  const badge = document.getElementById("connBadge");
  const status = document.getElementById("status");
  const enableButton = document.getElementById("enableSensors");
  const stepsEl = document.getElementById("valSteps");
  const stepState = document.getElementById("stepState");
  const accelEl = document.getElementById("valAccel");
  const axesEl = document.getElementById("valAxes");
  const detector = new PhoneStepDetector();
  const authSection = document.getElementById("phoneAuth");
  const sensorSection = document.getElementById("phoneSensors");
  const authError = document.getElementById("authError");
  const loginForm = document.getElementById("phoneLoginForm");
  let totalSteps = 0;
  let socket = null;
  let lastSendAt = 0;
  let listening = false;
  let startingSensors = false;
  let lastMotionAt = 0;
  let motionWatchTimer = null;
  let authenticated = false;
  let reconnectTimer = null;

  function setAuthenticated(value) {
    authenticated = Boolean(value);
    authSection.hidden = authenticated;
    sensorSection.hidden = !authenticated;
    if (!authenticated && socket) {
      socket.onclose = null;
      socket.close();
      socket = null;
    }
    if (authenticated) connect();
  }

  async function checkSession() {
    try {
      const response = await fetch("/api/v1/auth/me", { credentials: "include" });
      setAuthenticated(response.ok);
    } catch {
      setAuthenticated(false);
    }
  }

  loginForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    authError.textContent = "";
    const submit = loginForm.querySelector("button[type=submit]");
    submit.disabled = true;
    try {
      const response = await fetch("/api/v1/auth/login", {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: document.getElementById("phoneUsername").value.trim(),
          password: document.getElementById("phonePassword").value,
        }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        authError.textContent = data.detail || "Đăng nhập thất bại.";
        return;
      }
      document.getElementById("phonePassword").value = "";
      setAuthenticated(true);
    } catch {
      authError.textContent = "Không kết nối được tới máy chủ.";
    } finally {
      submit.disabled = false;
    }
  });

  function connect() {
    if (!authenticated) return;
    if (socket && socket.readyState <= WebSocket.OPEN) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(`${proto}//${location.host}/ws/sensors`);
    socket.onopen = () => {
      badge.textContent = "Đã kết nối";
      badge.classList.add("online");
      status.textContent = "Đã kết nối dashboard. Bật cảm biến để bắt đầu gửi dữ liệu.";
    };
    socket.onmessage = (event) => {
      try {
        const response = JSON.parse(event.data);
        if (response.event === "INVALID_PAYLOAD") {
          status.textContent = `Server từ chối mẫu cảm biến: ${response.error || "dữ liệu không hợp lệ"}`;
          return;
        }
        const steps = response.data?.total_steps;
        if (Number.isFinite(steps)) {
          totalSteps = Math.max(totalSteps, steps);
          stepsEl.textContent = String(totalSteps);
          stepState.textContent = "Đang ghi nhận bước từ cảm biến";
        }
        if (response.event === "SOS_VERIFY") {
          status.textContent = "Backend đang xác minh cảnh báo té ngã.";
        }
      } catch {
        // Ignore unrelated/unknown responses while keeping the sensor stream alive.
      }
    };
    socket.onclose = (event) => {
      socket = null;
      badge.textContent = "Mất kết nối";
      badge.classList.remove("online");
      if (event.code === 1008) {
        authError.textContent = "Phiên caregiver đã hết hạn. Hãy đăng nhập lại.";
        setAuthenticated(false);
        return;
      }
      status.textContent = "Mất kết nối máy chủ; đang thử kết nối lại.";
      if (!authenticated) return;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connect();
      }, 2500);
    };
    socket.onerror = () => socket.close();
  }

  function sendSample(x, y, z, now) {
    if (!socket || socket.readyState !== WebSocket.OPEN || now - lastSendAt < 40) return;
    lastSendAt = now;
    socket.send(JSON.stringify({ ax: x, ay: y, az: z, unit: "m/s2", timestamp: Date.now() / 1000 }));
  }

  function onMotion(event) {
    const acceleration = event.accelerationIncludingGravity || event.acceleration;
    if (!acceleration) return;
    const x = Number.isFinite(acceleration.x) ? acceleration.x : 0;
    const y = Number.isFinite(acceleration.y) ? acceleration.y : 0;
    const z = Number.isFinite(acceleration.z) ? acceleration.z : 0;
    const magnitude = Math.hypot(x, y, z);
    const now = Date.now();
    lastMotionAt = now;
    accelEl.textContent = `${magnitude.toFixed(2)} m/s²`;
    axesEl.textContent = `x: ${x.toFixed(2)} · y: ${y.toFixed(2)} · z: ${z.toFixed(2)} m/s²`;
    if (event.accelerationIncludingGravity) {
      const detected = detector.update(magnitude, now);
      if (detected > 0) {
        totalSteps += detected;
        stepsEl.textContent = String(totalSteps);
        stepState.textContent = "Đang ghi nhận bước từ cảm biến";
      }
    }
    sendSample(x, y, z, now);
  }

  async function startSensors() {
    if (listening || startingSensors) return;
    startingSensors = true;
    enableButton.disabled = true;
    try {
      if (typeof DeviceMotionEvent === "undefined") throw new Error("Trình duyệt không hỗ trợ cảm biến chuyển động.");
      if (typeof DeviceMotionEvent.requestPermission === "function") {
        const permission = await DeviceMotionEvent.requestPermission();
        if (permission !== "granted") throw new Error("Bạn chưa cấp quyền cảm biến chuyển động.");
      }
      window.addEventListener("devicemotion", onMotion, true);
      listening = true;
      enableButton.disabled = true;
      enableButton.textContent = "Cảm biến đang bật";
      status.textContent = "Đang đọc số bước chân và gia tốc từ điện thoại.";
      if (motionWatchTimer === null) motionWatchTimer = setInterval(() => {
        if (Date.now() - lastMotionAt > 3000) {
          status.textContent = "Chưa nhận mẫu cảm biến. Hãy kiểm tra quyền chuyển động và di chuyển nhẹ thiết bị.";
          stepState.textContent = "Đang chờ tín hiệu cảm biến";
        }
      }, 1500);
    } catch (error) {
      status.textContent = error.message || "Không thể bật cảm biến.";
      enableButton.disabled = false;
    } finally {
      startingSensors = false;
    }
  }

  enableButton.addEventListener("click", startSensors);
  checkSession();
})();
