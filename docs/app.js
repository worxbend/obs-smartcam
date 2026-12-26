(() => {
  // ---------------------------------------------------------------------------
  // 1. Copy-to-Clipboard Helpers
  // ---------------------------------------------------------------------------
  async function copyText(text, btn) {
    let ok = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        ok = true;
      } catch {
        ok = false;
      }
    }
    if (!ok) {
      const prevFocus = document.activeElement;
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.setAttribute("aria-hidden", "true");
      ta.style.position = "fixed";
      ta.style.top = "0";
      ta.style.left = "0";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      try {
        ta.select();
        ok = typeof document.execCommand === "function" && document.execCommand("copy") === true;
      } catch {
        ok = false;
      } finally {
        if (ta.parentNode) ta.parentNode.removeChild(ta);
        if (prevFocus && typeof prevFocus.focus === "function" && prevFocus.isConnected !== false) {
          prevFocus.focus({ preventScroll: true });
        }
      }
    }
    if (!btn) return;
    const prev = btn.dataset.prevText || btn.textContent;
    btn.dataset.prevText = prev;
    btn.classList.toggle("copied", ok);
    btn.classList.toggle("copy-failed", !ok);
    btn.textContent = ok ? "Copied!" : "Copy failed";
    clearTimeout(btn._copyTimer);
    btn._copyTimer = setTimeout(() => {
      btn.classList.remove("copied", "copy-failed");
      btn.textContent = prev;
    }, 1600);
  }

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const el = document.getElementById(btn.dataset.copyTarget);
      if (el) copyText(el.textContent.replace(/^\$\s*/, "").trim(), btn);
    });
  });

  // ---------------------------------------------------------------------------
  // 2. Playground Tabs, Reduced Motion & Viewport Visibility Lifecycle
  // ---------------------------------------------------------------------------
  const reducedMotionQuery = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  let reducedMotion = reducedMotionQuery ? reducedMotionQuery.matches : false;

  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  const tabPanels = Array.from(document.querySelectorAll(".tab-panel"));
  let activeTab = "reactions";
  let playgroundVisible = true;
  let gimbalActive = false;
  let maskDemoActive = false;

  function syncPlaygroundLoops() {
    const canRun = playgroundVisible && !document.hidden;

    if (vfxEngine) {
      if (activeTab === "reactions" && canRun) {
        vfxEngine.resume();
      } else {
        vfxEngine.pause();
        vfxEngine.clear();
      }
    }

    gimbalActive = activeTab === "gimbal" && canRun;
    if (gimbalActive) {
      if (reducedMotion) {
        stopGimbalLoop();
        renderGimbal(performance.now(), true);
      } else {
        startGimbalLoop();
      }
    } else {
      stopGimbalLoop();
      resetGimbalInteraction();
    }

    maskDemoActive = activeTab === "masks" && canRun;
    if (maskDemoActive) {
      resizeMaskCanvas();
      if (reducedMotion) {
        stopMaskDemoLoop();
        renderMaskDemo(performance.now(), true);
      } else {
        startMaskDemoLoop();
      }
    } else {
      stopMaskDemoLoop();
      resetMaskPhysics();
      releaseMaskRingBuf();
    }
  }

  function activateTab(tabId, focusTab = false) {
    activeTab = tabId;
    tabBtns.forEach((b) => {
      const on = b.dataset.tab === tabId;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
      b.setAttribute("tabindex", on ? "0" : "-1");
      if (focusTab && on) b.focus();
    });
    tabPanels.forEach((p) => {
      const on = p.id === `panel-${tabId}`;
      p.classList.toggle("active", on);
      p.hidden = !on;
    });
    if (tabId !== "gimbal") {
      stopGimbalLoop();
      resetGimbalInteraction();
    }
    if (tabId !== "masks") {
      stopMaskDemoLoop();
      resetMaskPhysics();
    }
    syncPlaygroundLoops();
  }

  tabBtns.forEach((b, idx) => {
    b.addEventListener("click", () => activateTab(b.dataset.tab, false));
    b.addEventListener("keydown", (e) => {
      let nextIdx = -1;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        nextIdx = (idx + 1) % tabBtns.length;
      } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        nextIdx = (idx - 1 + tabBtns.length) % tabBtns.length;
      } else if (e.key === "Home") {
        nextIdx = 0;
      } else if (e.key === "End") {
        nextIdx = tabBtns.length - 1;
      }
      if (nextIdx !== -1) {
        e.preventDefault();
        activateTab(tabBtns[nextIdx].dataset.tab, true);
      }
    });
  });

  // ---------------------------------------------------------------------------
  // 3. Reactions Live VFX Playground
  // ---------------------------------------------------------------------------
  const vfxCanvas = document.getElementById("vfx-canvas");
  const vfxStatus = document.getElementById("vfx-status");
  const vfxPrompt = document.getElementById("vfx-prompt");
  const vfxEngine = vfxCanvas && window.createSmartcamVfx ? window.createSmartcamVfx(vfxCanvas) : null;

  const REACTION_META = {
    hearts: "Two-Hand Heart (🫶) · Folded two-tone hearts",
    balloons: "1× Peace Sign (✌️) · Two-tone balloons",
    confetti: "2× Peace Signs (✌️✌️) · Paper, ribbons and stars",
    fireworks: "2× Thumbs Up (👍👍) · Peonies, rings and golden willows",
    rain: "2× Thumbs Down (👎👎) · Meteor shower",
    lasers: "2× Rock-On (🤘🤘) · Notes, guitars, microphones and waves",
    thumbs_up: "1× Thumbs Up (👍)",
    thumbs_down: "1× Thumbs Down (👎)"
  };

  function fireReaction(kind) {
    if (!vfxEngine) return;
    vfxEngine.trigger(kind);
    if (vfxPrompt) vfxPrompt.classList.add("faded");
    if (vfxStatus) vfxStatus.textContent = REACTION_META[kind] || kind;
  }

  document.querySelectorAll("[data-vfx]").forEach((btn) => {
    btn.addEventListener("click", () => fireReaction(btn.dataset.vfx));
  });

  // ---------------------------------------------------------------------------
  // 4. Animated Emotion Gallery
  // ---------------------------------------------------------------------------
  const EMOTIONS = [
    { name: "Happiness", aura: "radial-gradient(circle, #ffc31a, transparent 70%)", conf: "94%" },
    { name: "Surprise", aura: "radial-gradient(circle, #f9d65c, transparent 70%)", conf: "91%" },
    { name: "Anger", aura: "radial-gradient(circle, #f46d2f, transparent 70%)", conf: "88%" },
    { name: "Sadness", aura: "radial-gradient(circle, #8accdc, transparent 70%)", conf: "89%" },
    { name: "Fear", aura: "radial-gradient(circle, #efc9bf, transparent 70%)", conf: "86%" },
    { name: "Disgust", aura: "radial-gradient(circle, #86b34c, transparent 70%)", conf: "84%" },
    { name: "Contempt", aura: "radial-gradient(circle, #9696a0, transparent 70%)", conf: "82%" },
    { name: "Neutral", aura: "radial-gradient(circle, #5590ad, transparent 70%)", conf: "96%" }
  ];

  const emotionHeroImg = document.getElementById("emotion-hero-img");
  const emotionAura = document.getElementById("emotion-aura");
  const emotionNameEl = document.getElementById("emotion-name");
  const emotionConfEl = document.getElementById("emotion-conf");
  const emotionPill = document.getElementById("emotion-pill");
  const toggleLabelBtn = document.getElementById("toggle-label");
  const toggleAuraBtn = document.getElementById("toggle-aura");
  const emotionCards = document.querySelectorAll(".emotion-card");

  function selectEmotion(name) {
    const item = EMOTIONS.find((e) => e.name === name) || EMOTIONS[0];
    if (emotionHeroImg) {
      emotionHeroImg.src = `./assets/emojis/${item.name}.svg`;
      emotionHeroImg.alt = `${item.name} emoji`;
      emotionHeroImg.classList.remove("pop");
      void emotionHeroImg.offsetWidth;
      emotionHeroImg.classList.add("pop");
    }
    if (emotionAura) emotionAura.style.background = item.aura;
    if (emotionNameEl) emotionNameEl.textContent = item.name;
    if (emotionConfEl) emotionConfEl.textContent = item.conf;
    emotionCards.forEach((c) => {
      const on = c.dataset.emotion === item.name;
      c.classList.toggle("active", on);
      c.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  emotionCards.forEach((c) => c.addEventListener("click", () => selectEmotion(c.dataset.emotion)));

  if (toggleLabelBtn && emotionPill) {
    toggleLabelBtn.addEventListener("click", () => {
      const on = toggleLabelBtn.classList.toggle("on");
      toggleLabelBtn.setAttribute("aria-pressed", on ? "true" : "false");
      emotionPill.style.opacity = on ? "1" : "0";
    });
  }
  if (toggleAuraBtn && emotionAura) {
    toggleAuraBtn.addEventListener("click", () => {
      const on = toggleAuraBtn.classList.toggle("on");
      toggleAuraBtn.setAttribute("aria-pressed", on ? "true" : "false");
      emotionAura.style.opacity = on ? "0.42" : "0";
    });
  }
  selectEmotion("Happiness");

  // ---------------------------------------------------------------------------
  // 5. Interactive Gimbal Auto-Framing Simulator (Real Critically-Damped Spring)
  // ---------------------------------------------------------------------------
  const sensorCanvas = document.getElementById("gimbal-sensor");
  const outputCanvas = document.getElementById("gimbal-output");
  const faceDistSlider = document.getElementById("gimbal-size");
  const shapeBtns = document.querySelectorAll("[data-gimbal-shape]");
  const recenterBtn = document.getElementById("gimbal-recenter");

  function getStatTextNode(id) {
    const el = document.getElementById(id);
    if (!el) return null;
    if (!el.firstChild || el.firstChild.nodeType !== Node.TEXT_NODE) {
      el.textContent = el.textContent || "";
    }
    return el.firstChild;
  }
  const gimbalZoomNode = getStatTextNode("gimbal-stat-zoom");
  const gimbalCropNode = getStatTextNode("gimbal-stat-crop");
  const gimbalAnchorNode = getStatTextNode("gimbal-stat-anchor");

  let gimbalShape = "rect";
  let gimbalRaf = null;
  let gimbalSingleRaf = null;
  let gimbalLast = performance.now();
  let gimbalPhase = 0;

  function scheduleGimbalReducedRedraw() {
    if (!reducedMotion || !gimbalActive || document.hidden || gimbalSingleRaf !== null) return;
    gimbalSingleRaf = requestAnimationFrame((ts) => {
      gimbalSingleRaf = null;
      if (reducedMotion && gimbalActive && !document.hidden) {
        renderGimbal(ts, true);
      }
    });
  }

  const GIMBAL_MANUAL_HOLD_MS = 2200;
  const sim = {
    // Simulated face in normalized sensor coords [0..1]
    faceX: 0.52,
    faceY: 0.45,
    faceH: 0.24,
    pointerInside: false,
    manualHoldUntil: 0,
    swayStartTs: null,
    // Gimbal spring state (crop center cx, cy and zoom z)
    cx: 0.5,
    cy: 0.46,
    zoom: 1.45,
    vx: 0,
    vy: 0,
    vz: 0,
    deadzoneUnlocked: false
  };

  function stepCriticallyDamped(x, v, target, tau, dt) {
    const omega = 2.0 / Math.max(0.05, tau);
    const e = x - target;
    const exp = Math.exp(-omega * dt);
    const newX = target + (e + (v + omega * e) * dt) * exp;
    const newV = (v - omega * (v + omega * e) * dt) * exp;
    return [newX, newV];
  }

  function clampVal(v, lo, hi) {
    if (typeof v !== "number" || Number.isNaN(v)) return lo;
    return v < lo ? lo : v > hi ? hi : v;
  }

  if (faceDistSlider) {
    faceDistSlider.addEventListener("input", () => {
      sim.faceH = parseFloat(faceDistSlider.value);
      if (reducedMotion && gimbalActive) renderGimbal(performance.now(), true);
    });
  }

  shapeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      gimbalShape = btn.dataset.gimbalShape;
      shapeBtns.forEach((b) => {
        const on = b === btn;
        b.classList.toggle("on", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
      if (reducedMotion && gimbalActive) renderGimbal(performance.now(), true);
    });
  });

  if (recenterBtn) {
    recenterBtn.addEventListener("click", () => {
      const now = performance.now();
      sim.faceX = 0.5;
      sim.faceY = 0.46;
      sim.pointerInside = false;
      sim.manualHoldUntil = now + GIMBAL_MANUAL_HOLD_MS;
      sim.swayStartTs = null;
      sim.deadzoneUnlocked = true;
      if (reducedMotion && gimbalActive) renderGimbal(now, true);
    });
  }

  function clearGimbalPointer() {
    sim.pointerInside = false;
  }

  function resetGimbalInteraction() {
    clearGimbalPointer();
    sim.manualHoldUntil = 0;
    sim.swayStartTs = null;
  }

  if (sensorCanvas) {
    const updateFromEvent = (e) => {
      const r = sensorCanvas.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      const nx = clampVal((e.clientX - r.left) / Math.max(1, r.width), 0.14, 0.86);
      const ny = clampVal((e.clientY - r.top) / Math.max(1, r.height), 0.18, 0.82);
      sim.faceX = nx;
      sim.faceY = ny;
      sim.pointerInside = true;
      sim.manualHoldUntil = 0;
      sim.swayStartTs = null;
      scheduleGimbalReducedRedraw();
    };
    sensorCanvas.addEventListener("pointermove", updateFromEvent);
    sensorCanvas.addEventListener("pointerdown", updateFromEvent);
    sensorCanvas.addEventListener("pointerleave", clearGimbalPointer);
    sensorCanvas.addEventListener("pointercancel", clearGimbalPointer);
    sensorCanvas.addEventListener("pointerup", (e) => {
      if (e.pointerType !== "mouse") {
        sim.pointerInside = false;
        sim.manualHoldUntil = performance.now() + GIMBAL_MANUAL_HOLD_MS;
        sim.swayStartTs = null;
      }
    });
  }

  function drawStylizedPerson(c, x, y, h, showLandmarks) {
    const r = h * 0.52;
    // Shoulders
    c.fillStyle = "rgba(51, 65, 85, 0.92)";
    c.beginPath();
    c.ellipse(x, y + r * 1.9, r * 1.65, r * 1.15, 0, Math.PI, Math.PI * 2);
    c.fill();

    // Soft rim glow behind head
    const glow = c.createRadialGradient(x, y, r * 0.2, x, y, r * 1.8);
    glow.addColorStop(0, "rgba(56, 189, 248, 0.28)");
    glow.addColorStop(1, "rgba(56, 189, 248, 0)");
    c.fillStyle = glow;
    c.beginPath();
    c.arc(x, y, r * 1.8, 0, Math.PI * 2);
    c.fill();

    // Head oval
    const faceGrad = c.createRadialGradient(x - r * 0.25, y - r * 0.28, r * 0.1, x, y, r * 1.15);
    faceGrad.addColorStop(0, "#fde68a");
    faceGrad.addColorStop(0.55, "#f59e0b");
    faceGrad.addColorStop(1, "#b45309");
    c.fillStyle = faceGrad;
    c.beginPath();
    c.ellipse(x, y, r * 0.82, r, 0, 0, Math.PI * 2);
    c.fill();

    // Eyes & smile
    c.fillStyle = "#1e293b";
    c.beginPath();
    c.arc(x - r * 0.28, y - r * 0.12, Math.max(2, r * 0.09), 0, Math.PI * 2);
    c.arc(x + r * 0.28, y - r * 0.12, Math.max(2, r * 0.09), 0, Math.PI * 2);
    c.fill();
    c.strokeStyle = "#1e293b";
    c.lineWidth = Math.max(1.8, r * 0.075);
    c.lineCap = "round";
    c.beginPath();
    c.arc(x, y + r * 0.12, r * 0.28, 0.2, Math.PI - 0.2);
    c.stroke();

    if (showLandmarks) {
      // SCRFD 5-point landmarks
      const pts = [
        [x - r * 0.28, y - r * 0.12],
        [x + r * 0.28, y - r * 0.12],
        [x, y + r * 0.06],
        [x - r * 0.22, y + r * 0.34],
        [x + r * 0.22, y + r * 0.34]
      ];
      c.fillStyle = "#4ade80";
      for (const [px, py] of pts) {
        c.beginPath();
        c.arc(px, py, 3.0, 0, Math.PI * 2);
        c.fill();
      }
      c.strokeStyle = "rgba(74, 222, 128, 0.65)";
      c.lineWidth = 1.4;
      c.strokeRect(x - r * 0.9, y - r * 1.05, r * 1.8, r * 2.1);
    }
  }

  function renderGimbal(now, singleShot = false) {
    if (!singleShot) gimbalRaf = null;
    const dt = singleShot ? 0.016 : Math.min(0.05, Math.max(0.001, (now - gimbalLast) * 0.001));
    gimbalLast = now;

    if (!reducedMotion && !singleShot) {
      gimbalPhase += dt * 2.2;
    }

    if (!sim.pointerInside && !reducedMotion && now >= sim.manualHoldUntil) {
      if (sim.swayStartTs === null) {
        sim.swayStartTs = now;
      }
      // Gentle natural presenter sway when user isn't steering manually
      const t = (now - sim.swayStartTs) * 0.00075;
      sim.faceX = 0.5 + Math.sin(t) * 0.22;
      sim.faceY = 0.46 + Math.sin(t * 1.7) * 0.08;
    }

    const desiredZoom = clampVal(0.34 / sim.faceH, 1.0, 2.4);
    const aspectOut = gimbalShape === "rect" ? (16 / 9) : 1.0;
    const sensorAspect = 16 / 9;

    // Compute normalized crop size
    let baseW = 1.0;
    let baseH = 1.0;
    if (aspectOut < sensorAspect) {
      baseW = aspectOut / sensorAspect;
    } else {
      baseH = sensorAspect / aspectOut;
    }

    const targetCropW = baseW / desiredZoom;
    const targetCropH = baseH / desiredZoom;
    const desiredCx = clampVal(sim.faceX, targetCropW * 0.5, 1 - targetCropW * 0.5);
    const desiredCy = clampVal(sim.faceY + (0.5 - 0.42) * targetCropH, targetCropH * 0.5, 1 - targetCropH * 0.5);

    let dz = 0.045 * (baseW / sim.zoom);
    if (singleShot || reducedMotion) {
      sim.cx = desiredCx;
      sim.cy = desiredCy;
      sim.zoom = desiredZoom;
      sim.vx = 0;
      sim.vy = 0;
      sim.vz = 0;
      sim.deadzoneUnlocked = false;
      dz = 0.045 * (baseW / sim.zoom);
    } else {
      // Soft deadzone check matching AutoFramer behavior
      const dx = desiredCx - sim.cx;
      const dy = desiredCy - sim.cy;
      const dist = Math.hypot(dx, dy);
      let targetCx = sim.cx;
      let targetCy = sim.cy;
      if (sim.deadzoneUnlocked || dist > dz) {
        const pull = sim.deadzoneUnlocked ? 1.0 : (dist - dz) / dist;
        targetCx = sim.cx + dx * pull;
        targetCy = sim.cy + dy * pull;
        if (dist < 0.008) sim.deadzoneUnlocked = false;
      }

      [sim.cx, sim.vx] = stepCriticallyDamped(sim.cx, sim.vx, targetCx, 0.45, dt);
      [sim.cy, sim.vy] = stepCriticallyDamped(sim.cy, sim.vy, targetCy, 0.45, dt);
      [sim.zoom, sim.vz] = stepCriticallyDamped(sim.zoom, sim.vz, desiredZoom, 0.45 * 2.2, dt);
    }

    const cropW = baseW / sim.zoom;
    const cropH = baseH / sim.zoom;
    const clampedCx = clampVal(sim.cx, cropW * 0.5, 1 - cropW * 0.5);
    if (clampedCx !== sim.cx) {
      sim.cx = clampedCx;
      sim.vx = 0;
    }
    const clampedCy = clampVal(sim.cy, cropH * 0.5, 1 - cropH * 0.5);
    if (clampedCy !== sim.cy) {
      sim.cy = clampedCy;
      sim.vy = 0;
    }
    const cx = sim.cx;
    const cy = sim.cy;
    const x0 = cx - cropW * 0.5;
    const y0 = cy - cropH * 0.5;

    if (sensorCanvas) {
      const sctx = sensorCanvas.getContext("2d");
      const sw = sensorCanvas.width;
      const sh = sensorCanvas.height;
      sctx.clearRect(0, 0, sw, sh);

      // Studio sensor background
      const bg = sctx.createLinearGradient(0, 0, sw, sh);
      bg.addColorStop(0, "#0b1326");
      bg.addColorStop(1, "#0f172a");
      sctx.fillStyle = bg;
      sctx.fillRect(0, 0, sw, sh);

      // Subtle sensor grid
      sctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
      sctx.lineWidth = 1;
      for (let i = 1; i < 6; i++) {
        sctx.beginPath();
        sctx.moveTo((sw / 6) * i, 0);
        sctx.lineTo((sw / 6) * i, sh);
        sctx.stroke();
      }
      for (let j = 1; j < 4; j++) {
        sctx.beginPath();
        sctx.moveTo(0, (sh / 4) * j);
        sctx.lineTo(sw, (sh / 4) * j);
        sctx.stroke();
      }

      // Stylized face + 5 SCRFD landmarks
      drawStylizedPerson(sctx, sim.faceX * sw, sim.faceY * sh, sim.faceH * sh, true);

      // Dim region outside crop
      sctx.save();
      sctx.fillStyle = "rgba(2, 6, 23, 0.56)";
      sctx.beginPath();
      sctx.rect(0, 0, sw, sh);
      sctx.rect(x0 * sw, y0 * sh, cropW * sw, cropH * sh);
      sctx.fill("evenodd");
      sctx.restore();

      // Gimbal crop box
      sctx.strokeStyle = "#38bdf8";
      sctx.lineWidth = 2.4;
      sctx.strokeRect(x0 * sw, y0 * sh, cropW * sw, cropH * sh);

      // Deadzone ring
      sctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
      sctx.setLineDash([4, 4]);
      sctx.lineWidth = 1.2;
      sctx.beginPath();
      sctx.arc(cx * sw, cy * sh, dz * sw, 0, Math.PI * 2);
      sctx.stroke();
      sctx.setLineDash([]);

      // Sensor label
      sctx.fillStyle = "rgba(15, 23, 42, 0.8)";
      sctx.fillRect(10, 10, 224, 24);
      sctx.fillStyle = "#e2e8f0";
      sctx.font = "600 11px ui-monospace, monospace";
      sctx.fillText("V4L2 SENSOR (Move cursor)", 18, 26);
    }

    if (outputCanvas) {
      const octx = outputCanvas.getContext("2d");
      const ow = outputCanvas.width;
      const oh = outputCanvas.height;
      octx.clearRect(0, 0, ow, oh);

      // Draw cropped & framed OBS output preview
      octx.save();
      const maskCenterY = gimbalShape === "flame" ? oh * 0.54 : oh * 0.5;
      const traceGimbalMask = (rScale) => {
        const t = gimbalPhase;
        const rad = Math.min(ow, oh) * (gimbalShape === "fluid" ? 0.43 : 0.37) * rScale;
        const gvx = clampVal(sim.vx * 2.5, -1, 1);
        const gvy = clampVal(sim.vy * 2.5, -1, 1);
        const gsp = Math.hypot(gvx, gvy);
        const gang = Math.atan2(gvy, gvx);
        octx.beginPath();
        for (let i = 0; i <= 84; i++) {
          const a = (i / 84) * Math.PI * 2;
          let r = rad;
          if (gimbalShape === "fluid") {
            const sl = Math.cos(a) * gvx + Math.sin(a) * gvy;
            r = rad * (1 + 0.055 * Math.sin(3 * a + t * 1.4) + 0.032 * Math.cos(5 * a - t * 1.9) - sl * 0.09);
          } else if (gimbalShape === "flame") {
            const up = Math.max(0, -Math.sin(a) - Math.cos(a) * gvx * 0.55);
            const fl = 0.5 + 0.5 * Math.sin(4 * a - t * 3.8);
            r = rad * (1 + Math.pow(up, 1.5) * (0.2 + gsp * 0.22) * (0.65 + 0.55 * fl) + 0.03 * Math.sin(7 * a + t * 4.5));
          } else if (gimbalShape === "fireball") {
            const tail = gsp > 0.05 ? Math.pow(Math.max(0, Math.cos(a - (gang + Math.PI))), 2.0) * gsp * 0.26 : 0;
            const spk = 0.5 + 0.5 * Math.sin(6 * a - t * 4.8);
            r = rad * (1 + (0.06 + gsp * 0.1) * spk + tail);
          }
          const px = ow * 0.5 + Math.cos(a) * r;
          const py = maskCenterY + Math.sin(a) * r;
          if (i === 0) octx.moveTo(px, py);
          else octx.lineTo(px, py);
        }
        octx.closePath();
      };

      if (gimbalShape === "flame" || gimbalShape === "fireball") {
        // Outer fire glow behind clipped preview
        const fg = octx.createRadialGradient(ow * 0.5, maskCenterY, Math.min(ow, oh) * 0.28, ow * 0.5, maskCenterY, Math.min(ow, oh) * 0.54);
        fg.addColorStop(0, "rgba(255, 204, 64, 0.55)");
        fg.addColorStop(0.55, "rgba(255, 102, 20, 0.32)");
        fg.addColorStop(1, "rgba(214, 28, 18, 0)");
        octx.fillStyle = fg;
        octx.fillRect(0, 0, ow, oh);
      }

      if (gimbalShape === "circle") {
        octx.beginPath();
        octx.arc(ow * 0.5, oh * 0.5, Math.min(ow, oh) * 0.45, 0, Math.PI * 2);
        octx.clip();
      } else if (gimbalShape === "fluid" || gimbalShape === "flame" || gimbalShape === "fireball") {
        traceGimbalMask(1.0);
        octx.clip();
      }

      const bg = octx.createLinearGradient(0, 0, ow, oh);
      bg.addColorStop(0, "#101b36");
      bg.addColorStop(1, "#0b1120");
      octx.fillStyle = bg;
      octx.fillRect(0, 0, ow, oh);

      // Map face from sensor coords into cropped output viewport (1:1 maps into centered square)
      const isSquare = gimbalShape !== "rect";
      const viewW = isSquare ? Math.min(ow, oh) : ow;
      const viewH = isSquare ? Math.min(ow, oh) : oh;
      const viewX = (ow - viewW) * 0.5;
      const viewY = (oh - viewH) * 0.5;
      const relX = (sim.faceX - x0) / cropW;
      const relY = (sim.faceY - y0) / cropH;
      const relH = sim.faceH / cropH;
      drawStylizedPerson(octx, viewX + relX * viewW, viewY + relY * viewH, relH * viewH, false);
      octx.restore();

      if (gimbalShape === "circle") {
        octx.strokeStyle = "rgba(56, 189, 248, 0.6)";
        octx.lineWidth = 2.5;
        octx.beginPath();
        octx.arc(ow * 0.5, oh * 0.5, Math.min(ow, oh) * 0.45, 0, Math.PI * 2);
        octx.stroke();
      } else if (gimbalShape === "flame" || gimbalShape === "fireball") {
        octx.save();
        octx.globalCompositeOperation = "lighter";
        octx.shadowBlur = 0;
        octx.lineJoin = "round";
        octx.lineCap = "round";
        traceGimbalMask(1.0);

        octx.strokeStyle = "rgba(255, 72, 16, 0.20)";
        octx.lineWidth = 18;
        octx.stroke();

        octx.strokeStyle = "rgba(255, 72, 16, 0.34)";
        octx.lineWidth = 11;
        octx.stroke();

        octx.strokeStyle = "rgba(255, 102, 20, 0.72)";
        octx.lineWidth = 5.5;
        octx.stroke();

        octx.strokeStyle = "rgba(255, 204, 64, 0.88)";
        octx.lineWidth = 2.8;
        octx.stroke();

        octx.strokeStyle = "rgba(255, 250, 224, 0.94)";
        octx.lineWidth = 1.4;
        octx.stroke();
        octx.restore();
      }
    }

    if (gimbalZoomNode) {
      const zoomTxt = `${sim.zoom.toFixed(2)}×`;
      if (gimbalZoomNode.nodeValue !== zoomTxt) gimbalZoomNode.nodeValue = zoomTxt;
    }
    if (gimbalCropNode) {
      const cropTxt = `${Math.round(cropW * 1280)}×${Math.round(cropH * 720)}`;
      if (gimbalCropNode.nodeValue !== cropTxt) gimbalCropNode.nodeValue = cropTxt;
    }
    if (gimbalAnchorNode) {
      const anchorTxt = `(${cx.toFixed(2)}, ${cy.toFixed(2)})`;
      if (gimbalAnchorNode.nodeValue !== anchorTxt) gimbalAnchorNode.nodeValue = anchorTxt;
    }

    if (!singleShot && gimbalActive && !document.hidden && !reducedMotion) {
      gimbalRaf = requestAnimationFrame(renderGimbal);
    } else {
      gimbalRaf = null;
    }
  }

  function startGimbalLoop() {
    if (gimbalRaf !== null || !gimbalActive || document.hidden || reducedMotion) return;
    gimbalLast = performance.now();
    gimbalRaf = requestAnimationFrame(renderGimbal);
  }

  function stopGimbalLoop() {
    if (gimbalRaf !== null) {
      cancelAnimationFrame(gimbalRaf);
      gimbalRaf = null;
    }
    if (gimbalSingleRaf !== null) {
      cancelAnimationFrame(gimbalSingleRaf);
      gimbalSingleRaf = null;
    }
  }

  // ---------------------------------------------------------------------------
  // 5b. Interactive Fluid, Flame & Fireball Mask Playground (Tab 4)
  // ---------------------------------------------------------------------------
  const maskCanvas = document.getElementById("mask-demo-canvas");
  const maskEnergyVal = document.getElementById("mask-energy-val");
  const maskEnergyBar = document.getElementById("mask-energy-bar");
  const maskIntensitySlider = document.getElementById("mask-intensity");
  const maskStyleBtns = document.querySelectorAll("[data-mask-style]");
  const maskViewBtns = document.querySelectorAll("[data-mask-view]");
  const maskPaletteBtns = document.querySelectorAll("[data-mask-palette]");

  const MASK_PALETTES = {
    fire: { core: [255, 250, 224], inner: [255, 204, 64], mid: [255, 102, 20], outer: [214, 28, 18], glow: [255, 72, 16] },
    blue: { core: [232, 252, 255], inner: [104, 226, 255], mid: [36, 134, 255], outer: [26, 48, 198], glow: [56, 189, 248] },
    plasma: { core: [255, 238, 255], inner: [250, 128, 255], mid: [168, 62, 255], outer: [88, 22, 196], glow: [192, 92, 255] },
    emerald: { core: [236, 255, 232], inner: [110, 255, 152], mid: [18, 206, 114], outer: [8, 116, 78], glow: [52, 211, 153] },
    void: { core: [244, 240, 255], inner: [184, 152, 255], mid: [108, 68, 232], outer: [52, 24, 136], glow: [139, 92, 246] }
  };

  function mRgba(c, a) {
    return `rgba(${c[0]},${c[1]},${c[2]},${clampVal(a, 0, 1).toFixed(3)})`;
  }

  const maskParticleGlowCache = new Map();
  function getMaskParticleGlowSprite(key) {
    let spr = maskParticleGlowCache.get(key);
    if (spr) return spr;
    const pal = MASK_PALETTES[key] || MASK_PALETTES.fire;
    const s = 64;
    const half = s * 0.5;
    const c = document.createElement("canvas");
    c.width = s;
    c.height = s;
    const g = c.getContext("2d");
    const grad = g.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, mRgba(pal.core, 1.0));
    grad.addColorStop(0.5, mRgba(pal.inner, 0.65));
    grad.addColorStop(1.0, mRgba(pal.outer, 0.0));
    g.fillStyle = grad;
    g.fillRect(0, 0, s, s);
    maskParticleGlowCache.set(key, c);
    return c;
  }

  let maskStyle = "fireball";
  let maskView = "camera";
  let maskPalette = "fire";
  let maskIntensity = 1.1;
  let maskDpr = 1;
  let maskRaf = null;
  let maskSingleRaf = null;
  let maskLast = performance.now();

  function scheduleMaskReducedRedraw() {
    if (!reducedMotion || !maskDemoActive || document.hidden || maskSingleRaf !== null) return;
    maskSingleRaf = requestAnimationFrame((ts) => {
      maskSingleRaf = null;
      if (reducedMotion && maskDemoActive && !document.hidden) {
        renderMaskDemo(ts, true);
      }
    });
  }
  let maskPhase = 0;
  let lastMaskPct = -1;

  const mp = {
    rawVx: 0, rawVy: 0, rawE: 0,
    vx: 0, vy: 0, energy: 0, surge: 0,
    sloshX: 0, sloshY: 0, sloshVx: 0, sloshVy: 0,
    ptrOn: false, lx: 0.5, ly: 0.5, lts: 0,
    faceX: 0.5, faceY: 0.5
  };
  const maskParticles = [];
  const maskRingBuf = document.createElement("canvas");
  maskRingBuf.width = 0;
  maskRingBuf.height = 0;
  const maskRingCtx = maskRingBuf.getContext("2d");

  function releaseMaskRingBuf() {
    if (maskRingBuf.width !== 0 || maskRingBuf.height !== 0) {
      maskRingBuf.width = 0;
      maskRingBuf.height = 0;
    }
  }

  function resizeMaskCanvas() {
    if (!maskCanvas) return false;
    const rect = maskCanvas.getBoundingClientRect();
    const cssW = Math.round(rect.width || maskCanvas.clientWidth || 0);
    const cssH = Math.round(rect.height || maskCanvas.clientHeight || 0);
    if (cssW <= 0 || cssH <= 0) return false;
    const nextDpr = Math.min(2, window.devicePixelRatio || 1);
    const targetW = Math.max(1, Math.floor(cssW * nextDpr));
    const targetH = Math.max(1, Math.floor(cssH * nextDpr));
    const dprChanged = maskDpr !== nextDpr;
    maskDpr = nextDpr;
    if (maskCanvas.width !== targetW || maskCanvas.height !== targetH || dprChanged) {
      if (maskCanvas.width !== targetW || maskCanvas.height !== targetH) {
        maskCanvas.width = targetW;
        maskCanvas.height = targetH;
      }
      maskParticles.length = 0;
    }
    const ringW = (maskDemoActive && maskView === "ring") ? targetW : 0;
    const ringH = (maskDemoActive && maskView === "ring") ? targetH : 0;
    if (maskRingBuf.width !== ringW || maskRingBuf.height !== ringH) {
      maskRingBuf.width = ringW;
      maskRingBuf.height = ringH;
    }
    return true;
  }

  const onMaskResize = () => {
    if (maskDemoActive) {
      if (resizeMaskCanvas()) {
        if (reducedMotion) {
          renderMaskDemo(performance.now(), true);
        } else {
          startMaskDemoLoop();
        }
      }
    }
  };
  window.addEventListener("resize", onMaskResize);

  if (maskCanvas && typeof ResizeObserver !== "undefined") {
    new ResizeObserver(onMaskResize).observe(maskCanvas);
  }

  function syncMaskPaletteButtons() {
    const disabled = maskView === "mask";
    maskPaletteBtns.forEach((b) => {
      b.disabled = disabled;
    });
  }

  maskStyleBtns.forEach((b) => b.addEventListener("click", () => {
    if (maskStyle !== b.dataset.maskStyle) {
      maskStyle = b.dataset.maskStyle;
      maskParticles.length = 0;
    }
    maskStyleBtns.forEach((x) => {
      const on = x === b;
      x.classList.toggle("on", on);
      x.setAttribute("aria-pressed", on ? "true" : "false");
    });
    if (reducedMotion && maskDemoActive) renderMaskDemo(performance.now(), true);
  }));
  maskViewBtns.forEach((b) => b.addEventListener("click", () => {
    if (maskView !== b.dataset.maskView) {
      maskView = b.dataset.maskView;
      maskParticles.length = 0;
      resizeMaskCanvas();
    }
    maskViewBtns.forEach((x) => {
      const on = x === b;
      x.classList.toggle("on", on);
      x.setAttribute("aria-pressed", on ? "true" : "false");
    });
    syncMaskPaletteButtons();
    if (reducedMotion && maskDemoActive) renderMaskDemo(performance.now(), true);
  }));
  maskPaletteBtns.forEach((b) => b.addEventListener("click", () => {
    maskPalette = b.dataset.maskPalette;
    maskPaletteBtns.forEach((x) => {
      const on = x === b;
      x.classList.toggle("on", on);
      x.setAttribute("aria-pressed", on ? "true" : "false");
    });
    if (reducedMotion && maskDemoActive) renderMaskDemo(performance.now(), true);
  }));
  syncMaskPaletteButtons();
  if (maskIntensitySlider) {
    maskIntensitySlider.addEventListener("input", () => {
      maskIntensity = parseFloat(maskIntensitySlider.value) || 1.0;
      if (reducedMotion && maskDemoActive) renderMaskDemo(performance.now(), true);
    });
  }

  function resetMaskPhysics() {
    mp.ptrOn = false;
    mp.rawVx = 0;
    mp.rawVy = 0;
    mp.rawE = 0;
    mp.vx = 0;
    mp.vy = 0;
    mp.energy = 0;
    mp.surge = 0;
    mp.sloshX = 0;
    mp.sloshY = 0;
    mp.sloshVx = 0;
    mp.sloshVy = 0;
    mp.faceX = 0.5;
    mp.faceY = 0.5;
    maskParticles.length = 0;
    if (lastMaskPct !== 0) {
      lastMaskPct = 0;
      if (maskEnergyVal) maskEnergyVal.textContent = "0%";
      if (maskEnergyBar) maskEnergyBar.style.width = "0%";
    }
  }

  function clearMaskPointer(renderIfReduced = true) {
    mp.ptrOn = false;
    mp.rawVx = 0;
    mp.rawVy = 0;
    mp.rawE = 0;
    if (reducedMotion) {
      resetMaskPhysics();
      if (renderIfReduced && maskDemoActive) renderMaskDemo(performance.now(), true);
    }
  }

  if (maskCanvas) {
    const onPtr = (e) => {
      const r = maskCanvas.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      const nx = clampVal((e.clientX - r.left) / Math.max(1, r.width), 0, 1);
      const ny = clampVal((e.clientY - r.top) / Math.max(1, r.height), 0, 1);
      const now = performance.now();
      if (mp.ptrOn) {
        const dt = Math.max(0.008, (now - mp.lts) * 0.001);
        const vx = Math.tanh(((nx - mp.lx) / dt) * 0.85);
        const vy = Math.tanh(((ny - mp.ly) / dt) * 0.85);
        mp.rawVx = vx;
        mp.rawVy = vy;
        mp.rawE = Math.min(1.15, Math.hypot(vx, vy) * 1.1);
      }
      mp.ptrOn = true;
      mp.lx = nx;
      mp.ly = ny;
      mp.faceX = 0.5 + (nx - 0.5) * 0.16;
      mp.faceY = 0.5 + (ny - 0.5) * 0.14;
      mp.lts = now;
      scheduleMaskReducedRedraw();
    };
    maskCanvas.addEventListener("pointermove", onPtr);
    maskCanvas.addEventListener("pointerdown", onPtr);
    maskCanvas.addEventListener("pointerleave", () => clearMaskPointer(true));
    maskCanvas.addEventListener("pointercancel", () => clearMaskPointer(true));
    maskCanvas.addEventListener("pointerup", (e) => {
      if (e.pointerType !== "mouse") clearMaskPointer(true);
    });
  }

  function maskFbm(a, t) {
    return (
      0.52 * Math.sin(a * 3.0 + t * 2.7 + 0.4) +
      0.28 * Math.sin(a * 5.0 - t * 4.3 + 1.9) +
      0.14 * Math.sin(a * 8.0 + t * 6.1 + 3.2) +
      0.06 * Math.sin(a * 13.0 - t * 8.9 + 5.1)
    );
  }

  function renderMaskDemo(now, singleShot = false) {
    if (!singleShot) maskRaf = null;
    if (!maskCanvas || maskCanvas.width <= 0 || maskCanvas.height <= 0) {
      return;
    }
    const dt = singleShot ? 0.016 : Math.min(0.05, Math.max(0.001, (now - maskLast) * 0.001));
    maskLast = now;

    if (mp.ptrOn && !reducedMotion && now - mp.lts > 1200) {
      mp.ptrOn = false;
    }

    if (!mp.ptrOn) {
      if (!reducedMotion) {
        // Gentle idle figure-eight motion showcase when user hasn't moved cursor yet
        const tt = now * 0.0011;
        const sx = Math.cos(tt) * 0.38;
        const sy = Math.cos(tt * 2.0) * 0.14;
        mp.rawVx = sx;
        mp.rawVy = sy;
        mp.rawE = Math.min(0.75, Math.hypot(sx, sy) * 1.15);
        mp.faceX = 0.5 + Math.sin(tt) * 0.05;
        mp.faceY = 0.5 + Math.sin(tt * 2.0) * 0.025;
      } else {
        mp.rawVx = 0;
        mp.rawVy = 0;
        mp.rawE = 0;
      }
    } else if (now - mp.lts > 85) {
      const dec = Math.exp(-dt * 6.5);
      mp.rawVx *= dec;
      mp.rawVy *= dec;
      mp.rawE *= dec;
    }

    const prevE = mp.energy;
    const av = 1 - Math.exp(-dt / 0.075);
    const ae = 1 - Math.exp(-dt / (mp.rawE > mp.energy ? 0.055 : 0.28));
    mp.vx += (mp.rawVx - mp.vx) * av;
    mp.vy += (mp.rawVy - mp.vy) * av;
    mp.energy += (mp.rawE - mp.energy) * ae;
    mp.surge = Math.min(1.3, mp.surge * Math.exp(-dt / 0.32) + Math.max(0, mp.energy - prevE) * 2.8);

    mp.sloshVx += ((mp.vx * 0.9 - mp.sloshX) * 28 - mp.sloshVx * 6.2) * dt;
    mp.sloshVy += ((mp.vy * 0.9 - mp.sloshY) * 28 - mp.sloshVy * 6.2) * dt;
    mp.sloshX = clampVal(mp.sloshX + mp.sloshVx * dt, -1, 1);
    mp.sloshY = clampVal(mp.sloshY + mp.sloshVy * dt, -1, 1);

    const act = Math.min(1.3, mp.energy);
    const speed = Math.hypot(mp.vx, mp.vy);
    const moveAngle = Math.atan2(mp.vy, mp.vx);
    if (!reducedMotion) maskPhase += dt * (1.0 + act * 1.15);

    const mw = maskCanvas.width;
    const mh = maskCanvas.height;
    const mc = maskCanvas.getContext("2d");
    mc.clearRect(0, 0, mw, mh);

    const cx = mw * 0.5;
    const cy = mh * (maskStyle === "flame" ? 0.55 : 0.5);
    const r0 = Math.min(mw, mh) * (maskStyle === "fluid" ? 0.37 : 0.32);
    const pal = MASK_PALETTES[maskPalette] || MASK_PALETTES.fire;

    const steps = 128;
    const pts = new Array(steps);
    for (let i = 0; i < steps; i++) {
      const th = (i / steps) * Math.PI * 2;
      const ct = Math.cos(th), st = Math.sin(th);
      let r = r0;
      if (maskStyle === "fluid") {
        const d =
          0.42 * Math.sin(2 * th + maskPhase * 0.72 + 0.3) +
          0.30 * Math.sin(3 * th - maskPhase * 1.13 + 1.7) +
          0.16 * Math.sin(4 * th + maskPhase * 1.61 + 3.1) +
          0.08 * Math.sin(5 * th - maskPhase * 2.07 + 4.8);
        const sd = ct * mp.sloshX + st * mp.sloshY;
        const qs = (sd * sd - 0.35 * (mp.sloshX * mp.sloshX + mp.sloshY * mp.sloshY)) * 0.24;
        const rip = act * 0.036 * Math.sin(8 * th - maskPhase * 6.8 + sd * 5);
        const disp = (0.068 * (1 + act * 0.9) * d - sd * 0.14 + qs + rip) * maskIntensity;
        r = r0 * Math.max(0.55, 1 + disp);
      } else if (maskStyle === "flame") {
        const wx = -mp.vx * 0.85, wy = -1.0 - mp.vy * 0.35;
        const wl = Math.hypot(wx, wy) || 1;
        const crown = Math.pow(Math.max(0, ct * (wx / wl) + st * (wy / wl)), 1.55);
        const tb = maskFbm(th - (wx / wl) * 0.45, maskPhase * (1.55 + act * 1.15));
        const tg = Math.pow(Math.max(0, 0.5 + 0.5 * Math.sin(th * 4 + Math.sin(maskPhase * 2.4) * 1.2 - maskPhase * 3.1)), 1.6);
        const rise = crown * (0.17 + 0.20 * act + 0.12 * mp.surge) * maskIntensity * (0.62 + 0.55 * tg + 0.35 * tb);
        r = r0 * (1 + 0.03 * (1 + act) * maskFbm(th * 2.0 + 1.4, maskPhase * 2.1) + rise);
      } else {
        const ta = moveAngle + Math.PI;
        const tail = speed > 0.02 ? Math.pow(Math.max(0, Math.cos(th - ta)), 2.1) * Math.min(1, speed * 1.15) * (0.28 + 0.16 * mp.surge) * maskIntensity : 0;
        const bow = speed > 0.02 ? Math.pow(Math.max(0, Math.cos(th - moveAngle)), 2.0) * Math.min(0.08, speed * 0.065) : 0;
        const tb = maskFbm(th, maskPhase * (1.9 + act * 1.4));
        const spk = Math.pow(Math.max(0, 0.5 + 0.5 * Math.sin(th * 6 - maskPhase * 4.5 + tb * 1.6)), 2.2);
        const radF = (0.06 + 0.11 * act + 0.09 * mp.surge) * maskIntensity * (0.45 + 0.55 * spk + 0.35 * tb);
        r = r0 * (1 - bow + radF + tail * (0.72 + 0.45 * Math.sin(th * 7 - maskPhase * 7.5 + tb * 2)));
      }
      pts[i] = { th, r, x: cx + ct * r, y: cy + st * r };
    }

    const tracePts = (c) => {
      c.beginPath();
      for (let i = 0; i < pts.length; i++) {
        if (i === 0) c.moveTo(pts[i].x, pts[i].y);
        else c.lineTo(pts[i].x, pts[i].y);
      }
      c.closePath();
    };

    const drawTongues = (c) => {
      const cnt = maskStyle === "fireball" ? 32 : 24;
      const wx = -mp.vx * 0.95;
      const wy = maskStyle === "flame" ? (-1.05 - mp.vy * 0.45) : (-0.38 - mp.vy * 0.95);
      c.save();
      c.globalCompositeOperation = "lighter";
      for (let k = 0; k < cnt; k++) {
        const i = Math.floor((k * pts.length) / cnt);
        const p = pts[i];
        const nx = Math.cos(p.th), ny = Math.sin(p.th);
        const wt = maskStyle === "flame"
          ? 0.25 + 1.05 * Math.pow(Math.max(0, -ny), 1.1)
          : 0.58 + 0.95 * Math.pow(speed > 0.02 ? Math.max(0, -(nx * mp.vx + ny * mp.vy) / Math.max(0.15, speed)) : 0, 1.5) * Math.min(1, speed * 1.2);
        const fl = 0.55 + 0.45 * Math.sin(p.th * 5 + maskPhase * 5.8 + i * 1.7) * Math.cos(maskPhase * 3.1 - i * 0.9);
        const len = r0 * (0.17 + 0.25 * act + 0.16 * mp.surge) * maskIntensity * wt * fl;
        if (len < 3) continue;
        const bh = r0 * (0.09 + 0.03 * fl);
        const tx = -ny, ty = nx;
        const dx = nx * (maskStyle === "fireball" ? 0.65 : 0.42) + wx * (maskStyle === "fireball" ? 0.75 : 0.95);
        const dy = ny * (maskStyle === "fireball" ? 0.65 : 0.42) + wy * (maskStyle === "fireball" ? 0.75 : 0.95);
        const dl = Math.hypot(dx, dy) || 1;
        const ux = dx / dl, uy = dy / dl;
        const sw = Math.sin(maskPhase * 7.2 + i * 2.3) * len * 0.22;
        const tipX = p.x + ux * len + tx * sw, tipY = p.y + uy * len + ty * sw;
        const midX = p.x + ux * len * 0.52 - tx * sw * 0.4, midY = p.y + uy * len * 0.52 - ty * sw * 0.4;
        const g = c.createLinearGradient(p.x, p.y, tipX, tipY);
        g.addColorStop(0, mRgba(pal.core, 0.45 + 0.25 * act));
        g.addColorStop(0.3, mRgba(pal.inner, 0.58 + 0.2 * act));
        g.addColorStop(0.7, mRgba(pal.mid, 0.34 + 0.16 * act));
        g.addColorStop(1, mRgba(pal.outer, 0));
        c.fillStyle = g;
        c.beginPath();
        c.moveTo(p.x - tx * bh, p.y - ty * bh);
        c.quadraticCurveTo(midX - tx * bh * 0.55, midY - ty * bh * 0.55, tipX, tipY);
        c.quadraticCurveTo(midX + tx * bh * 0.55, midY + ty * bh * 0.55, p.x + tx * bh, p.y + ty * bh);
        c.closePath();
        c.fill();
      }
      c.restore();
    };

    const drawParticles = (c, whiteOnly, canSpawn = true) => {
      if (canSpawn && !reducedMotion) {
        const rate = maskStyle === "fluid" ? (6 + act * 26) : (26 + act * 68 + mp.surge * 80);
        const nSpawn = Math.floor(rate * dt) + (Math.random() < (rate * dt) % 1 ? 1 : 0);
        for (let s = 0; s < nSpawn; s++) {
          const p = pts[Math.floor(Math.random() * pts.length)];
          const nx = Math.cos(p.th), ny = Math.sin(p.th);
          if (maskStyle === "flame" && ny > 0.45 && Math.random() < 0.72) continue;
          const out = r0 * (0.28 + Math.random() * 0.55 + act * 0.75 + mp.surge * 0.65);
          const vx = nx * out * (maskStyle === "fireball" ? 0.9 : 0.45) - mp.vx * r0 * (1.2 + Math.random() * 0.8);
          const vy = ny * out * (maskStyle === "fireball" ? 0.9 : 0.45) + (maskStyle === "flame" ? -r0 * (0.85 + Math.random() * 0.65) : -r0 * 0.25) - mp.vy * r0 * 1.1;
          if (maskParticles.length >= 130) maskParticles.shift();
          maskParticles.push({ x: p.x, y: p.y, vx, vy, sz: (1.8 + Math.random() * 3.6) * maskDpr * maskIntensity, age: 0, life: 0.4 + Math.random() * 0.7, seed: Math.random() * 6.28 });
        }
      }
      if (maskParticles.length === 0) return;

      const glowSprite = whiteOnly ? null : getMaskParticleGlowSprite(maskPalette);
      c.save();
      if (!whiteOnly) c.globalCompositeOperation = "lighter";
      for (let i = maskParticles.length - 1; i >= 0; i--) {
        const pt = maskParticles[i];
        pt.age += dt;
        if (pt.age >= pt.life) { maskParticles.splice(i, 1); continue; }
        const k = pt.age / pt.life;
        const dg = Math.exp(-dt * 1.4);
        pt.vx = pt.vx * dg + Math.sin(maskPhase * 6 + pt.seed) * r0 * 0.35 * dt - mp.vx * r0 * 0.75 * dt;
        pt.vy = pt.vy * dg + (maskStyle === "fluid" ? 0 : -r0 * 0.52 * dt) - mp.vy * r0 * 0.6 * dt;
        pt.x += pt.vx * dt;
        pt.y += pt.vy * dt;
        const al = Math.sin(Math.min(1, k * 4) * Math.PI * 0.5) * Math.pow(1 - k, 1.35);
        const rd = Math.max(0.8, pt.sz * (1 - k * 0.65));
        if (whiteOnly) {
          c.fillStyle = `rgba(255,255,255,${al.toFixed(3)})`;
          c.beginPath();
          c.arc(pt.x, pt.y, rd, 0, Math.PI * 2);
          c.fill();
        } else {
          c.globalAlpha = 1.0;
          c.strokeStyle = mRgba(k < 0.35 ? pal.core : (k < 0.7 ? pal.inner : pal.mid), al * 0.9);
          c.lineWidth = rd * 0.95;
          c.lineCap = "round";
          c.beginPath();
          c.moveTo(pt.x - pt.vx * 0.032, pt.y - pt.vy * 0.032);
          c.lineTo(pt.x, pt.y);
          c.stroke();
          const gr = rd * 2.2;
          c.globalAlpha = al;
          c.drawImage(glowSprite, pt.x - gr, pt.y - gr, gr * 2, gr * 2);
        }
      }
      c.restore();
    };

    if (maskView === "mask") {
      mc.save();
      tracePts(mc);
      mc.fillStyle = "#ffffff";
      mc.fill();
      drawParticles(mc, true, maskStyle !== "fluid" || act > 0.25);
      mc.restore();
    } else if (maskView === "ring") {
      if (maskRingBuf.width !== mw || maskRingBuf.height !== mh) {
        maskRingBuf.width = mw;
        maskRingBuf.height = mh;
      }
      maskRingCtx.clearRect(0, 0, mw, mh);
      const bg = maskRingCtx.createRadialGradient(cx, cy, r0 * 0.78, cx, cy, r0 * (1.45 + 0.25 * act));
      bg.addColorStop(0, mRgba(pal.inner, 0));
      bg.addColorStop(0.35, mRgba(pal.mid, (maskStyle === "fluid" ? 0.26 : 0.44) * maskIntensity));
      bg.addColorStop(0.75, mRgba(pal.outer, 0.18 * maskIntensity));
      bg.addColorStop(1, mRgba(pal.outer, 0));
      maskRingCtx.fillStyle = bg;
      maskRingCtx.fillRect(0, 0, mw, mh);
      if (maskStyle !== "fluid") drawTongues(maskRingCtx);
      const isFluid = maskStyle === "fluid";
      const auraScale = (1.0 + 0.45 * act) * maskDpr * maskIntensity;
      maskRingCtx.save();
      maskRingCtx.globalCompositeOperation = "lighter";
      maskRingCtx.shadowBlur = 0;
      maskRingCtx.lineJoin = "round";
      maskRingCtx.lineCap = "round";
      tracePts(maskRingCtx);

      maskRingCtx.strokeStyle = mRgba(pal.glow, isFluid ? 0.16 : 0.22);
      maskRingCtx.lineWidth = (isFluid ? 24 : 30) * auraScale;
      maskRingCtx.stroke();

      maskRingCtx.strokeStyle = mRgba(pal.glow, isFluid ? 0.28 : 0.36);
      maskRingCtx.lineWidth = (isFluid ? 14 : 18) * auraScale;
      maskRingCtx.stroke();

      maskRingCtx.strokeStyle = mRgba(pal.mid, 0.78);
      maskRingCtx.lineWidth = (isFluid ? 7 : 10) * maskDpr * maskIntensity;
      maskRingCtx.stroke();

      maskRingCtx.strokeStyle = mRgba(pal.inner, 0.90);
      maskRingCtx.lineWidth = (isFluid ? 3.5 : 5) * maskDpr * maskIntensity;
      maskRingCtx.stroke();

      maskRingCtx.strokeStyle = mRgba(pal.core, 0.95);
      maskRingCtx.lineWidth = (isFluid ? 1.8 : 2.4) * maskDpr;
      maskRingCtx.stroke();
      maskRingCtx.restore();

      maskRingCtx.save();
      maskRingCtx.globalCompositeOperation = "destination-out";
      const cutoutInset = (isFluid ? 3.0 : 4.5) * maskDpr;
      maskRingCtx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const ir = Math.max(0, pts[i].r - cutoutInset);
        const ix = cx + Math.cos(pts[i].th) * ir;
        const iy = cy + Math.sin(pts[i].th) * ir;
        if (i === 0) maskRingCtx.moveTo(ix, iy);
        else maskRingCtx.lineTo(ix, iy);
      }
      maskRingCtx.closePath();
      maskRingCtx.fillStyle = "#000";
      maskRingCtx.fill();
      maskRingCtx.restore();
      drawParticles(maskRingCtx, false, true);
      mc.drawImage(maskRingBuf, 0, 0);
    } else {
      // Camera + Aura preview (clipped stylized presenter + roaring fire/liquid aura)
      mc.save();
      mc.globalCompositeOperation = "lighter";
      const bg = mc.createRadialGradient(cx, cy, r0 * 0.7, cx, cy, r0 * (1.48 + 0.26 * act));
      bg.addColorStop(0, mRgba(pal.inner, (maskStyle === "fluid" ? 0.25 : 0.55) * maskIntensity));
      bg.addColorStop(0.5, mRgba(pal.mid, (maskStyle === "fluid" ? 0.16 : 0.4) * maskIntensity));
      bg.addColorStop(1, mRgba(pal.outer, 0));
      mc.fillStyle = bg;
      mc.fillRect(0, 0, mw, mh);
      mc.restore();

      if (maskStyle !== "fluid") drawTongues(mc);

      mc.save();
      tracePts(mc);
      mc.clip();
      const camBg = mc.createLinearGradient(0, 0, mw, mh);
      camBg.addColorStop(0, "#172554");
      camBg.addColorStop(1, "#0b1120");
      mc.fillStyle = camBg;
      mc.fillRect(0, 0, mw, mh);
      drawStylizedPerson(mc, mp.faceX * mw, mp.faceY * mh + (maskStyle === "flame" ? 16 * maskDpr : 0), r0 * 0.92, false);
      mc.restore();

      const isFluid = maskStyle === "fluid";
      const auraScale = (1.0 + 0.45 * act) * maskDpr * maskIntensity;
      mc.save();
      mc.globalCompositeOperation = "lighter";
      mc.shadowBlur = 0;
      mc.lineJoin = "round";
      mc.lineCap = "round";
      tracePts(mc);

      mc.strokeStyle = mRgba(pal.glow, isFluid ? 0.14 : 0.20);
      mc.lineWidth = (isFluid ? 22 : 28) * auraScale;
      mc.stroke();

      mc.strokeStyle = mRgba(pal.glow, isFluid ? 0.24 : 0.34);
      mc.lineWidth = (isFluid ? 13 : 17) * auraScale;
      mc.stroke();

      mc.strokeStyle = mRgba(pal.mid, isFluid ? 0.56 : 0.72);
      mc.lineWidth = (isFluid ? 6.5 : 9.5) * maskDpr * maskIntensity;
      mc.stroke();

      mc.strokeStyle = mRgba(pal.inner, 0.86);
      mc.lineWidth = (isFluid ? 3.2 : 4.6) * maskDpr * maskIntensity;
      mc.stroke();

      mc.strokeStyle = mRgba(pal.core, 0.92);
      mc.lineWidth = (isFluid ? 1.5 : 2.0) * maskDpr;
      mc.stroke();

      if (maskStyle === "fireball" && speed > 0.14) {
        mc.strokeStyle = mRgba(pal.glow, Math.min(0.32, speed * 0.35));
        mc.lineWidth = (10 + speed * 8) * maskDpr;
        mc.beginPath();
        mc.arc(cx, cy, r0 * 0.98, moveAngle - 0.68, moveAngle + 0.68);
        mc.stroke();

        mc.strokeStyle = mRgba(pal.core, Math.min(0.8, speed * 0.8));
        mc.lineWidth = (3.5 + speed * 4) * maskDpr;
        mc.stroke();
      }
      mc.restore();

      drawParticles(mc, false, true);
    }

    const pct = Math.round(clampVal(mp.energy, 0, 1) * 100);
    if (pct !== lastMaskPct) {
      lastMaskPct = pct;
      if (maskEnergyVal) maskEnergyVal.textContent = `${pct}%`;
      if (maskEnergyBar) maskEnergyBar.style.width = `${pct}%`;
    }

    if (!singleShot && maskDemoActive && !document.hidden && !reducedMotion) {
      maskRaf = requestAnimationFrame(renderMaskDemo);
    } else {
      maskRaf = null;
    }
  }

  function startMaskDemoLoop() {
    if (maskRaf !== null || !maskDemoActive || document.hidden || reducedMotion) return;
    if (!resizeMaskCanvas()) return;
    maskLast = performance.now();
    maskRaf = requestAnimationFrame(renderMaskDemo);
  }

  function stopMaskDemoLoop() {
    if (maskRaf !== null) {
      cancelAnimationFrame(maskRaf);
      maskRaf = null;
    }
    if (maskSingleRaf !== null) {
      cancelAnimationFrame(maskSingleRaf);
      maskSingleRaf = null;
    }
  }

  document.addEventListener("visibilitychange", syncPlaygroundLoops);

  if (reducedMotionQuery) {
    const onReducedMotionChange = (e) => {
      reducedMotion = e.matches;
      resetMaskPhysics();
      syncPlaygroundLoops();
    };
    if (typeof reducedMotionQuery.addEventListener === "function") {
      reducedMotionQuery.addEventListener("change", onReducedMotionChange);
    } else if (typeof reducedMotionQuery.addListener === "function") {
      reducedMotionQuery.addListener(onReducedMotionChange);
    }
  }

  const playgroundShell = document.querySelector(".playground-shell");
  if (playgroundShell && typeof IntersectionObserver !== "undefined") {
    const io = new IntersectionObserver((entries) => {
      const entry = entries[entries.length - 1];
      if (!entry) return;
      playgroundVisible = entry.isIntersecting;
      syncPlaygroundLoops();
    }, { threshold: 0.01 });
    io.observe(playgroundShell);
  }

  function onWindowBlur() {
    resetGimbalInteraction();
    clearMaskPointer(true);
  }
  window.addEventListener("blur", onWindowBlur);

  // The browser may keep the page and show it again later (back/forward cache).
  window.addEventListener("pagehide", () => {
    stopGimbalLoop();
    stopMaskDemoLoop();
    resetGimbalInteraction();
    resetMaskPhysics();
    releaseMaskRingBuf();
    if (vfxEngine) {
      vfxEngine.pause();
      vfxEngine.clear();
    }
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) syncPlaygroundLoops();
  });

  // ---------------------------------------------------------------------------
  // 6. Interactive OBS Browser Source URL Builder
  // ---------------------------------------------------------------------------
  const routeOpts = document.querySelectorAll(".route-opt");
  const builderControls = document.getElementById("builder-controls");
  const builderUrlEl = document.getElementById("builder-url");
  const builderSizeEl = document.getElementById("builder-size");
  const builderModeEl = document.getElementById("builder-mode");
  const builderTipEl = document.getElementById("builder-tip");

  const ROUTE_CONFIG = {
    "/camera": {
      size: "1280 × 720 (or 600 × 600)",
      mode: "MJPEG + Motion/Framing SSE",
      tip: "Tip: Try shape=fireball or flame for live fire aura (enabled by default), or shape=fluid with border=1 for a colored liquid aura! Press S to cycle shapes or P to cycle palettes in OBS Interact.",
      options: [
        { key: "mirror", label: "mirror=1 (selfie flip)", type: "bool", def: true },
        { key: "shape", label: "shape", type: "select", choices: ["", "circle", "rounded", "fluid", "flame", "fireball"], def: "" },
        { key: "palette", label: "palette", type: "select", choices: ["", "fire", "blue", "plasma", "emerald", "void"], def: "" },
        { key: "border", label: "border", type: "select", choices: ["", "1", "0"], def: "" },
        { key: "fit", label: "fit", type: "select", choices: ["", "cover", "contain"], def: "" },
        { key: "debug", label: "debug=1 (minimap HUD)", type: "bool", def: false }
      ]
    },
    "/reactions": {
      size: "1280 × 720 (match canvas)",
      mode: "60 FPS Canvas VFX SSE",
      tip: "Tip: Add ?debug=1 and press keys 1–8 in OBS Interact mode to preview all 8 VFX.",
      options: [
        { key: "framed", label: "framed=1 (align with /camera)", type: "bool", def: true },
        { key: "mirror", label: "mirror=1 (match mirrored cam)", type: "bool", def: true },
        { key: "debug", label: "debug=1 (hold bar + poses)", type: "bool", def: false }
      ]
    },
    "/emotion": {
      size: "1280 × 720 (tracked) or 400 × 400",
      mode: "Animated Emotion SSE",
      tip: "Tip: Enable track=1 & framed=1 to float emojis right beside your face over /camera.",
      options: [
        { key: "track", label: "track=1 (follow face)", type: "bool", def: true },
        { key: "framed", label: "framed=1 (align with /camera)", type: "bool", def: true },
        { key: "mirror", label: "mirror=1 (selfie flip)", type: "bool", def: true },
        { key: "label", label: "label=1 (glass pill)", type: "bool", def: false },
        { key: "style", label: "style", type: "select", choices: ["", "unicode"], def: "" },
        { key: "debug", label: "debug=1 (preview 1–8, C cal)", type: "bool", def: false }
      ]
    },
    "/mask": {
      size: "600 × 600",
      mode: "Movement-Reactive Mask / Fire Ring",
      tip: "Tip: Reacts live to face & body movement! Use mode=mask for white OBS Alpha/Color Mask, or mode=ring to layer a hollow glowing fireball/flame frame over any camera.",
      options: [
        { key: "style", label: "style", type: "select", choices: ["", "fluid", "flame", "fireball"], def: "fireball" },
        { key: "mode", label: "mode", type: "select", choices: ["", "mask", "ring", "fire"], def: "ring" },
        { key: "palette", label: "palette", type: "select", choices: ["", "fire", "blue", "plasma", "emerald", "void"], def: "" },
        { key: "mirror", label: "mirror=1 (match selfie flip)", type: "bool", def: true },
        { key: "reactive", label: "reactive=1 (also emotion-reactive)", type: "bool", def: false },
        { key: "preview", label: "preview=1 (mouse test + grid)", type: "bool", def: false },
        { key: "debug", label: "debug=1 (motion telemetry HUD)", type: "bool", def: false }
      ]
    }
  };

  let currentRoute = "/camera";
  let currentVals = {};
  let builderControlEls = {};

  function isDynamicCameraShape(s) {
    return s === "fluid" || s === "flame" || s === "fireball";
  }

  function setBuilderOptionDisabled(key, disabled) {
    const entry = builderControlEls[key];
    if (!entry) return;
    entry.input.disabled = disabled;
    entry.label.classList.toggle("is-disabled", disabled);
  }

  function updateBuilderUrl(changedKey = "") {
    const cfg = ROUTE_CONFIG[currentRoute];
    const params = new URLSearchParams();
    let isFluidCamera = false;
    let autoFluidBorder = false;
    const disabledKeys = new Set();

    if (currentRoute === "/camera") {
      const dynamicShape = isDynamicCameraShape(currentVals.shape);
      isFluidCamera = currentVals.shape === "fluid";

      if (!dynamicShape) {
        disabledKeys.add("border");
        disabledKeys.add("palette");
      } else {
        if (isFluidCamera) {
          if (changedKey === "border" && !currentVals.border) {
            if (currentVals.palette) {
              currentVals.palette = "";
              if (builderControlEls.palette) builderControlEls.palette.input.value = "";
            }
          } else if (Boolean(currentVals.palette) && !currentVals.border) {
            currentVals.border = "1";
            if (builderControlEls.border) builderControlEls.border.input.value = "1";
            autoFluidBorder = true;
          }
        }
        if (currentVals.border === "0") {
          disabledKeys.add("palette");
        }
      }
    } else if (currentRoute === "/emotion") {
      if (!currentVals.track) {
        disabledKeys.add("framed");
        disabledKeys.add("mirror");
      }
    } else if (currentRoute === "/mask") {
      const effectiveStyle = currentVals.style || "fluid";
      const effectiveMode = currentVals.mode || (effectiveStyle === "fluid" ? "mask" : "fire");
      if (effectiveMode === "mask") {
        disabledKeys.add("palette");
      }
    }

    cfg.options.forEach((opt) => {
      const isDisabled = disabledKeys.has(opt.key);
      setBuilderOptionDisabled(opt.key, isDisabled);
      if (isDisabled) return;
      const val = currentVals[opt.key];
      if (opt.type === "bool" && val) {
        params.set(opt.key, "1");
      } else if (opt.type === "select" && val) {
        params.set(opt.key, val);
      }
    });

    let tip = cfg.tip;
    if (isFluidCamera) {
      if (autoFluidBorder) {
        tip = "Tip: shape=fluid needs border=1 for its colored liquid aura, so border was set to 1 for your selected palette (set border: 0 to hide the aura).";
      } else if (!currentVals.border) {
        tip = "Tip: shape=fluid renders a borderless organic clip by default — set border: 1 (or choose a palette) to enable its colored liquid aura.";
      } else if (currentVals.border === "0") {
        tip = "Tip: border=0 hides the colored liquid aura on shape=fluid; set border: 1 to show the liquid aura.";
      } else {
        tip = "Tip: shape=fluid with border=1 renders a movement-reactive colored liquid aura! Pick a palette (default: blue) or press P in OBS Interact to cycle.";
      }
    }

    const qs = params.toString();
    const url = `http://127.0.0.1:8787${currentRoute}${qs ? "?" + qs : ""}`;
    if (builderUrlEl) builderUrlEl.textContent = url;
    if (builderSizeEl) builderSizeEl.textContent = cfg.size;
    if (builderModeEl) builderModeEl.textContent = cfg.mode;
    if (builderTipEl) builderTipEl.textContent = tip;
  }

  function renderBuilderRoute(route) {
    currentRoute = route;
    const cfg = ROUTE_CONFIG[route];
    currentVals = {};
    builderControlEls = {};
    cfg.options.forEach((opt) => { currentVals[opt.key] = opt.def; });

    routeOpts.forEach((btn) => {
      const on = btn.dataset.route === route;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });

    if (builderControls) {
      builderControls.innerHTML = "";
      cfg.options.forEach((opt) => {
        if (opt.type === "bool") {
          const lbl = document.createElement("label");
          lbl.className = "opt-check";
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.checked = !!opt.def;
          cb.addEventListener("change", () => {
            currentVals[opt.key] = cb.checked;
            updateBuilderUrl(opt.key);
          });
          lbl.appendChild(cb);
          lbl.appendChild(document.createTextNode(opt.label));
          builderControlEls[opt.key] = { label: lbl, input: cb };
          builderControls.appendChild(lbl);
        } else if (opt.type === "select") {
          const wrap = document.createElement("label");
          wrap.className = "opt-check";
          wrap.textContent = `${opt.key}: `;
          const sel = document.createElement("select");
          sel.className = "opt-select";
          opt.choices.forEach((ch) => {
            const o = document.createElement("option");
            o.value = ch;
            o.textContent = ch || "default";
            sel.appendChild(o);
          });
          sel.value = opt.def;
          sel.addEventListener("change", () => {
            currentVals[opt.key] = sel.value;
            updateBuilderUrl(opt.key);
          });
          wrap.appendChild(sel);
          builderControlEls[opt.key] = { label: wrap, input: sel };
          builderControls.appendChild(wrap);
        }
      });
    }
    updateBuilderUrl();
  }

  routeOpts.forEach((btn) => btn.addEventListener("click", () => renderBuilderRoute(btn.dataset.route)));
  renderBuilderRoute("/camera");

  // ---------------------------------------------------------------------------
  // 7. Modular CLI Preset Switcher
  // ---------------------------------------------------------------------------
  const CLI_PRESETS = {
    full: {
      cmd: "./obs-smartcam --device 0 --quiet",
      note: "Runs all modules simultaneously: gimbal auto-framing (/camera), 8 gesture reactions (/reactions), emotions (/emotion), and fluid mask (/mask)."
    },
    camera: {
      cmd: "./obs-smartcam --device 0 --no-emotion --no-reactions",
      note: "Lighter: auto-framing webcam only, without the MediaPipe hand models and the emotion classifier."
    },
    reactions: {
      cmd: "./obs-smartcam --device 0 --no-emotion",
      note: "Gimbal auto-framing plus hand gesture reactions without emotion recognition."
    },
    square: {
      cmd: "./obs-smartcam --device 0 --frame-aspect 1:1 --frame-size 720x720",
      note: "Perfect 1:1 square auto-framed camera feed for circular or fluid-masked OBS layouts (/camera?shape=circle)."
    },
    emotion: {
      cmd: "./obs-smartcam --device 0 --no-camera --no-reactions --calibrate --emotions Happiness,Surprise,Anger",
      note: "Emotion overlay only with startup neutral-face calibration (skips MJPEG encoding & hand models)."
    },
    background: {
      cmd: "./obs-smartcam --device 0 --remove-background",
      note: "Shows only you on green: add a Chroma Key filter to the camera source in OBS. Use --background blur to keep a blurred room instead."
    }
  };

  const presetTabs = document.querySelectorAll(".preset-tab");
  const presetCmd = document.getElementById("cli-preset-code");
  const presetNote = document.getElementById("cli-preset-note");

  function selectPreset(id) {
    const p = CLI_PRESETS[id] || CLI_PRESETS.full;
    presetTabs.forEach((t) => {
      const on = t.dataset.preset === id;
      t.classList.toggle("active", on);
      t.setAttribute("aria-pressed", on ? "true" : "false");
    });
    if (presetCmd) presetCmd.textContent = p.cmd;
    if (presetNote) presetNote.textContent = p.note;
  }

  presetTabs.forEach((t) => t.addEventListener("click", () => selectPreset(t.dataset.preset)));
  selectPreset("full");
})();
