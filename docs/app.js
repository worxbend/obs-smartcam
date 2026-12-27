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
    { name: "Happiness", conf: "94%" },
    { name: "Surprise", conf: "91%" },
    { name: "Anger", conf: "88%" },
    { name: "Sadness", conf: "89%" },
    { name: "Fear", conf: "86%" },
    { name: "Disgust", conf: "84%" },
    { name: "Contempt", conf: "82%" },
    { name: "Neutral", conf: "96%" }
  ];

  const emotionHeroImg = document.getElementById("emotion-hero-img");
  const emotionNameEl = document.getElementById("emotion-name");
  const emotionConfEl = document.getElementById("emotion-conf");
  const emotionPill = document.getElementById("emotion-pill");
  const toggleLabelBtn = document.getElementById("toggle-label");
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
      const nx = clamp((e.clientX - r.left) / Math.max(1, r.width), 0.14, 0.86);
      const ny = clamp((e.clientY - r.top) / Math.max(1, r.height), 0.18, 0.82);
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

    const desiredZoom = clamp(0.34 / sim.faceH, 1.0, 2.4);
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
    const desiredCx = clamp(sim.faceX, targetCropW * 0.5, 1 - targetCropW * 0.5);
    const desiredCy = clamp(sim.faceY + (0.5 - 0.42) * targetCropH, targetCropH * 0.5, 1 - targetCropH * 0.5);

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
    const clampedCx = clamp(sim.cx, cropW * 0.5, 1 - cropW * 0.5);
    if (clampedCx !== sim.cx) {
      sim.cx = clampedCx;
      sim.vx = 0;
    }
    const clampedCy = clamp(sim.cy, cropH * 0.5, 1 - cropH * 0.5);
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
        const gvx = clamp(sim.vx * 2.5, -1, 1);
        const gvy = clamp(sim.vy * 2.5, -1, 1);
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
  let lastMaskPct = -1;

  // The engine of the app, with numbers of its own for this small canvas.
  const maskEngine = createMaskEngine({
    points: 128,
    maxSurge: 1.3,
    maxActivity: 1.3,
    fluid: {
      squash: 0.24, ripple: 0.036, slosh: 0.14, wobbleGain: 0.9,
      waves: [[2, 0.42, 0.72, 0.3], [3, 0.30, -1.13, 1.7], [4, 0.16, 1.61, 3.1], [5, 0.08, -2.07, 4.8]]
    },
    flame: { body: () => 1, rise: [0.17, 0.20, 0.12], turbulence: 0.35, flicker: 0.03, flickerGain: 1 },
    fireball: {
      tail: [0.28, 0.16], tailFlicker: [0.72, 0.45], bow: { max: 0.08, gain: 0.065 }, corona: [0.06, 0.11, 0.09], surge: 0
    },
    tongues: {
      length: [0.17, 0.25], base: [0.09, 0.03],
      stops: [[0, "core", 0.45, 0.25], [0.3, "inner", 0.58, 0.2], [0.7, "mid", 0.34, 0.16]]
    },
    particles: {
      max: 130,
      rate: { fluid: [6, 26, 0], fire: [26, 68, 80] },
      out: [0.28, 0.55, 0.75, 0.65], windX: [1.2, 0.8], windY: 1.1, lift: [0.85, 0.65], fall: 0.25,
      size: { fluid: [1.8, 3.6], fire: [1.8, 3.6] }, sizeScale: [0, 1], life: { fluid: [0.4, 0.7], fire: [0.4, 0.7] },
      drag: { fluid: 1.4, fire: 1.4 }, pull: 0.75, rise: 0.52, glowStop: [0.5, 0.65], glowRadius: 2.2
    }
  });
  const maskPhys = maskEngine.phys;
  const maskPointer = { on: false, x: 0.5, y: 0.5, movedAt: 0 };
  const maskPerson = { x: 0.5, y: 0.5 }; // center of the face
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
      maskEngine.clearParticles();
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
      maskEngine.clearParticles();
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
      maskEngine.clearParticles();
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

  function showMaskEnergy(pct) {
    if (pct === lastMaskPct) return;
    lastMaskPct = pct;
    if (maskEnergyVal) maskEnergyVal.textContent = `${pct}%`;
    if (maskEnergyBar) maskEnergyBar.style.width = `${pct}%`;
  }

  function resetMaskPhysics() {
    maskPointer.on = false;
    maskPerson.x = 0.5;
    maskPerson.y = 0.5;
    maskEngine.reset();
    showMaskEnergy(0);
  }

  function setMaskMotion(vx, vy, energy) {
    maskPhys.rawVx = vx;
    maskPhys.rawVy = vy;
    maskPhys.rawEnergy = energy;
  }

  function clearMaskPointer() {
    maskPointer.on = false;
    setMaskMotion(0, 0, 0);
    if (reducedMotion) {
      resetMaskPhysics();
      if (maskDemoActive) renderMaskDemo(performance.now(), true);
    }
  }

  if (maskCanvas) {
    const onPtr = (e) => {
      const r = maskCanvas.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      const nx = clamp((e.clientX - r.left) / Math.max(1, r.width), 0, 1);
      const ny = clamp((e.clientY - r.top) / Math.max(1, r.height), 0, 1);
      const now = performance.now();
      if (maskPointer.on) {
        const dt = Math.max(0.008, (now - maskPointer.movedAt) * 0.001);
        const vx = Math.tanh(((nx - maskPointer.x) / dt) * 0.85);
        const vy = Math.tanh(((ny - maskPointer.y) / dt) * 0.85);
        setMaskMotion(vx, vy, Math.min(1.15, Math.hypot(vx, vy) * 1.1));
      }
      Object.assign(maskPointer, { on: true, x: nx, y: ny, movedAt: now });
      maskPerson.x = 0.5 + (nx - 0.5) * 0.16;
      maskPerson.y = 0.5 + (ny - 0.5) * 0.14;
      scheduleMaskReducedRedraw();
    };
    maskCanvas.addEventListener("pointermove", onPtr);
    maskCanvas.addEventListener("pointerdown", onPtr);
    maskCanvas.addEventListener("pointerleave", clearMaskPointer);
    maskCanvas.addEventListener("pointercancel", clearMaskPointer);
    maskCanvas.addEventListener("pointerup", (e) => {
      if (e.pointerType !== "mouse") clearMaskPointer();
    });
  }

  function updateMaskInput(now, dt) {
    if (reducedMotion) {
      if (!maskPointer.on) setMaskMotion(0, 0, 0);
    } else if (now - maskPointer.movedAt > 1200) {
      maskPointer.on = false;
    }
    if (maskPointer.on) {
      if (now - maskPointer.movedAt > 85) fadeMotion(maskPhys, dt);
    } else if (!reducedMotion) {
      // A gentle figure eight until the visitor moves the pointer.
      const t = now * 0.0011;
      const vx = Math.cos(t) * 0.38, vy = Math.cos(t * 2) * 0.14;
      setMaskMotion(vx, vy, Math.min(0.75, Math.hypot(vx, vy) * 1.15));
      maskPerson.x = 0.5 + Math.sin(t) * 0.05;
      maskPerson.y = 0.5 + Math.sin(t * 2) * 0.025;
    }
  }

  // Here the intensity slider also changes the waves of the liquid.
  function siteFluidRadius(theta, f) {
    const wave = maskEngine.fluidRadius(theta, f) / f.r0 - 1;
    return f.r0 * Math.max(0.55, 1 + wave * f.intensity);
  }

  function drawMaskParticles(c, f) {
    if (!reducedMotion) maskEngine.spawnParticles(f);
    maskEngine.drawParticles(c, f);
  }

  function drawMaskView(c, f) {
    const calm = f.style === "fluid" && f.act <= 0.25; // no drops then
    if (!calm && !reducedMotion) maskEngine.spawnParticles(f);
    maskEngine.drawWhiteMask(c, f);
  }

  function drawRingView(c, f) {
    const { cx, cy, r0, act, pal, intensity } = f;
    const { width, height } = maskCanvas;
    const fluid = f.style === "fluid";
    if (maskRingBuf.width !== width || maskRingBuf.height !== height) {
      maskRingBuf.width = width;
      maskRingBuf.height = height;
    }
    maskRingCtx.clearRect(0, 0, width, height);
    const bloom = maskRingCtx.createRadialGradient(cx, cy, r0 * 0.78, cx, cy, r0 * (1.45 + 0.25 * act));
    bloom.addColorStop(0, rgba(pal.inner, 0));
    bloom.addColorStop(0.35, rgba(pal.mid, (fluid ? 0.26 : 0.44) * intensity));
    bloom.addColorStop(0.75, rgba(pal.outer, 0.18 * intensity));
    bloom.addColorStop(1, rgba(pal.outer, 0));
    maskRingCtx.fillStyle = bloom;
    maskRingCtx.fillRect(0, 0, width, height);
    if (!fluid) maskEngine.drawTongues(maskRingCtx, f);
    maskEngine.drawHollowRim(maskRingCtx, f);
    drawMaskParticles(maskRingCtx, f);
    c.drawImage(maskRingBuf, 0, 0);
  }

  // A stylized presenter in the mask, with the burning or liquid rim around it.
  function drawCameraView(c, f) {
    const { cx, cy, r0, act, pal, intensity } = f;
    const { width, height } = maskCanvas;
    const fluid = f.style === "fluid";
    c.save();
    c.globalCompositeOperation = "lighter";
    const bloom = c.createRadialGradient(cx, cy, r0 * 0.7, cx, cy, r0 * (1.48 + 0.26 * act));
    bloom.addColorStop(0, rgba(pal.inner, (fluid ? 0.25 : 0.55) * intensity));
    bloom.addColorStop(0.5, rgba(pal.mid, (fluid ? 0.16 : 0.4) * intensity));
    bloom.addColorStop(1, rgba(pal.outer, 0));
    c.fillStyle = bloom;
    c.fillRect(0, 0, width, height);
    c.restore();
    if (!fluid) maskEngine.drawTongues(c, f);

    c.save();
    traceContour(c, f.pts);
    c.clip();
    const room = c.createLinearGradient(0, 0, width, height);
    room.addColorStop(0, "#172554");
    room.addColorStop(1, "#0b1120");
    c.fillStyle = room;
    c.fillRect(0, 0, width, height);
    const lower = f.style === "flame" ? 16 * f.dpr : 0;
    drawStylizedPerson(c, maskPerson.x * width, maskPerson.y * height + lower, r0 * 0.92, false);
    c.restore();

    maskEngine.drawPictureRim(c, f);
    drawMaskParticles(c, f);
  }

  function renderMaskDemo(now, singleShot = false) {
    if (!singleShot) maskRaf = null;
    if (!maskCanvas || maskCanvas.width <= 0 || maskCanvas.height <= 0) return;
    const dt = singleShot ? 0.016 : Math.min(0.05, Math.max(0.001, (now - maskLast) * 0.001));
    maskLast = now;
    updateMaskInput(now, dt);

    const { width, height } = maskCanvas;
    const f = maskEngine.step(dt, {
      style: maskStyle, palette: maskPalette, intensity: maskIntensity, wobble: 0.068, tempo: reducedMotion ? 0 : 1, dpr: maskDpr,
      cx: width * 0.5,
      cy: height * (maskStyle === "flame" ? 0.55 : 0.5),
      r0: Math.min(width, height) * (maskStyle === "fluid" ? 0.37 : 0.32)
    });
    f.pts = maskStyle === "fluid" ? maskEngine.contour(f, siteFluidRadius) : maskEngine.contour(f);

    const c = maskCanvas.getContext("2d");
    c.clearRect(0, 0, width, height);
    if (maskView === "mask") drawMaskView(c, f);
    else if (maskView === "ring") drawRingView(c, f);
    else drawCameraView(c, f);
    showMaskEnergy(Math.round(clamp(maskPhys.energy, 0, 1) * 100));

    if (!singleShot && maskDemoActive && !document.hidden && !reducedMotion) maskRaf = requestAnimationFrame(renderMaskDemo);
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
    clearMaskPointer();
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
        { key: "label", label: "label=1 (name + confidence)", type: "bool", def: false },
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
