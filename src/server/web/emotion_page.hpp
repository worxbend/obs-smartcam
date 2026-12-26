#pragma once

#include <string_view>

namespace ofe {

// Emotion overlay page (/emotion, /): animated flat faces drawn on a canvas.
// The art comes from /emoji/art.json. Supports ?track=1&framed=1&mirror=1, ?label=1, ?style=unicode, ?debug=1.
inline constexpr std::string_view kEmotionPageHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OBS Face Emotion Overlay</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent !important;
    font-family: ui-rounded, "Nunito", "Segoe UI", system-ui, sans-serif;
    user-select: none;
  }
  #stage {
    position: relative;
    width: 100%;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
  }

  /* Outer anchor: layout and face tracking. The body inside it handles showing and hiding. */
  #badge {
    --color: #ffc31a;
    position: relative;
    will-change: left, top;
  }
  #badge.tracked {
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
  }
  #badge.tracked.positioned {
    transition: left 125ms cubic-bezier(0.22, 1, 0.36, 1),
                top 125ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  #badge-body {
    display: flex;
    flex-direction: column;
    align-items: center;
    opacity: 0;
    transform: scale(0.6);
    transition: opacity 160ms ease-in, transform 160ms ease-in;
  }
  #badge.visible #badge-body {
    opacity: 1;
    transform: scale(1);
    transition: opacity 120ms ease-out, transform 120ms ease-out;
  }

  #emoji-wrap {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    width: var(--face, 192px);
    height: var(--face, 192px);
  }
  #face {
    display: block;
    width: 100%;
    height: 100%;
  }
  #glyph {
    display: none;
    font-size: calc(var(--face, 192px) * 0.8);
    line-height: 1;
    font-family: "Noto Color Emoji", "Apple Color Emoji", "Segoe UI Emoji", sans-serif;
  }
  #emoji-wrap.unicode #face { display: none; }
  #emoji-wrap.unicode #glyph { display: block; }

  /* Label (?label=1) */
  #caption {
    display: none;
    margin-top: -4px;
    padding: 6px 16px;
    border-radius: 999px;
    background: var(--color);
    color: #333;
    font-size: 17px;
    font-weight: 800;
    white-space: pre;
  }
  #caption.show { display: block; }

  #debug-bar {
    position: fixed;
    left: 12px;
    bottom: 12px;
    padding: 7px 12px;
    border-radius: 10px;
    background: rgba(30, 30, 34, 0.88);
    color: #fff;
    font-size: 12.5px;
    display: none;
    z-index: 20;
  }
  #debug-bar.show { display: block; }
</style>
</head>
<body>
<div id="stage">
  <div id="badge">
    <div id="badge-body">
      <div id="emoji-wrap">
        <canvas id="face"></canvas>
        <span id="glyph"></span>
      </div>
      <div id="caption"></div>
    </div>
  </div>
</div>
<div id="debug-bar"></div>
<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const trackMode = params.get("track") === "1";
  const framedMode = params.get("framed") === "1";
  const mirrorMode = params.get("mirror") === "1";
  const showLabel = params.get("label") === "1";
  const debugMode = params.get("debug") === "1";
  const unicodeMode = params.get("style") === "unicode";

  const badge = document.getElementById("badge");
  const emojiWrap = document.getElementById("emoji-wrap");
  const faceCanvas = document.getElementById("face");
  const faceCtx = faceCanvas.getContext("2d");
  const glyph = document.getElementById("glyph");
  const caption = document.getElementById("caption");
  const debugBar = document.getElementById("debug-bar");

  if (trackMode) badge.classList.add("tracked");
  if (showLabel) caption.classList.add("show");
  emojiWrap.classList.add("unicode"); // until the art has loaded
  if (debugMode) {
    debugBar.classList.add("show");
    debugBar.textContent = "DEBUG: keys 1-8 preview, 0 hide, c calibrate | connecting...";
  }

  // --face covers the face and the margin around it, where tears and steam go.
  function resize() {
    const target = trackMode
      ? Math.min(330, Math.max(120, window.innerWidth * 0.2))
      : Math.min(700, Math.min(window.innerWidth, window.innerHeight) * 0.85);
    badge.style.setProperty("--face", `${Math.round(target)}px`);
    faceCanvas.width = faceCanvas.height = Math.round(target * Math.min(2, window.devicePixelRatio || 1));
  }
  resize();
  window.addEventListener("resize", resize);

  const EMOTIONS = [
    "Anger", "Contempt", "Disgust", "Fear",
    "Happiness", "Neutral", "Sadness", "Surprise"
  ];
  const EMOTION_SET = new Set(EMOTIONS);
  const UNICODE_EMOJI = {
    Anger: "😠",
    Contempt: "😒",
    Disgust: "🤢",
    Fear: "😨",
    Happiness: "😄",
    Neutral: "😐",
    Sadness: "😢",
    Surprise: "😲"
  };

  let currentEmotion = "";
  let es = null;
  let connGen = 0;
  let retryTimer = null;
  let retryDelayMs = 500;
  let positionRafId = null;
  let destroyed = false;
  let previewUntil = 0; // debug keys pause live updates for a while

  function cancelPositionRaf() {
    if (positionRafId !== null) {
      cancelAnimationFrame(positionRafId);
      positionRafId = null;
    }
  }

  // --- flat faces: keep faceShapes() in step with face_shapes() in src/overlay/flat_face.cpp ---
  const MARGIN = 20;
  const POSE_MS = 2600, MORPH_MS = 180, BLINK_SLOT_MS = 1900, BLINK_MS = 200, GLANCE_MS = 1300;
  // Parts by position: 2-5 are the eyes (4 and 5 look around), 8-13 the mouth.

  // Same formula as art_noise() in src/overlay/flat_art.cpp.
  function noise(slot, item, channel) {
    let h = Math.imul(slot, 0x9E3779B1) ^ Math.imul(item + 1, 0x85EBCA77) ^ Math.imul(channel + 1, 0xC2B2AE3D);
    h = Math.imul(h ^ (h >>> 15), 0x85EBCA6B);
    h = Math.imul(h ^ (h >>> 13), 0xC2B2AE35);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  const pick = (u, count) => Math.floor(u * count);
  const ease = (v) => {
    const u = Math.min(1, Math.max(0, v));
    return u * u * (3 - 2 * u);
  };
  const mix = (a, b, w) => a + (b - a) * w;
  function mixColor(a, b, w) {
    let out = 0;
    for (const shift of [16, 8, 0]) out |= Math.floor(mix((a >> shift) & 255, (b >> shift) & 255, w) + 0.5) << shift;
    return out;
  }
  const opaque = (rgb) => (0xff000000 | rgb) >>> 0;
  function centerOf(o) {
    let lx = 1e9, ly = 1e9, hx = -1e9, hy = -1e9;
    for (let i = 0; i < o.length; i += 2) {
      lx = Math.min(lx, o[i]);
      hx = Math.max(hx, o[i]);
      ly = Math.min(ly, o[i + 1]);
      hy = Math.max(hy, o[i + 1]);
    }
    return [(lx + hx) / 2, (ly + hy) / 2];
  }

  function faceShapes(outlines, face, t, sinceSwitch) {
    const sec = t / 1000;
    const slotOf = (period) => Math.floor(t / period);

    // Which expression, and how far into it (w = 0..1).
    let active = 0, w = 0;
    const poseSlot = slotOf(POSE_MS);
    if (noise(poseSlot, 0, 0) < 0.8) {
      active = 1 + pick(noise(poseSlot, 1, 0), face.poses.length - 1);
      const into = (t % POSE_MS) - pick(noise(poseSlot, 2, 0), 400);
      const hold = 1200 + pick(noise(poseSlot, 3, 0), 900);
      w = ease(into / MORPH_MS) * ease((hold - into) / MORPH_MS);
      // A new face first shows its resting look.
      if (sinceSwitch >= 0 && sinceSwitch < 1000) w *= ease((sinceSwitch - 700) / 300);
    }
    const a = face.poses[0], b = face.poses[active];
    const eyes = mix(a.eyes, b.eyes, w);

    let blink = 0;
    const blinkSlot = slotOf(BLINK_SLOT_MS);
    const blinkInto = (t % BLINK_SLOT_MS) - pick(noise(blinkSlot, 5, 0), BLINK_SLOT_MS - BLINK_MS);
    if (noise(blinkSlot, 4, 0) < 0.75 && blinkInto >= 0 && blinkInto < BLINK_MS) {
      blink = Math.sin((Math.PI * blinkInto) / BLINK_MS) * eyes;
    }
    const glanceSlot = slotOf(GLANCE_MS), g = ease((t % GLANCE_MS) / 150);
    const target = (s, axis) => (noise(s, 6, 0) < 0.4 ? 0 : (noise(s, 7, axis) * 2 - 1) * face.glance);
    const lookX = mix(target(glanceSlot - 1, 0), target(glanceSlot, 0), g) * eyes;
    const lookY = mix(target(glanceSlot - 1, 1), target(glanceSlot, 1), g) * eyes * 0.5;
    const talk = 1 + mix(a.talk, b.talk, w) * Math.sin(2 * Math.PI * 4 * sec);

    // Whole-head motion.
    const pop = sinceSwitch >= 0 && sinceSwitch < 900
      ? 1 - 0.45 * Math.exp((-7 * sinceSwitch) / 1000) * Math.cos((14 * sinceSwitch) / 1000)
      : 1;
    const hop = Math.abs(Math.sin(Math.PI * 2.2 * sec));
    const bounce = mix(a.bounce, b.bounce, w);
    const breath = 0.012 * Math.sin(sec * 2.4) + 0.006 * bounce * (hop - 0.6);
    const sx = pop * (1 - breath), sy = pop * (1 + breath);
    const angle = ((mix(a.tilt, b.tilt, w) + 1.6 * Math.sin(sec * 1.3)) * Math.PI) / 180;
    const ca = Math.cos(angle), sa = Math.sin(angle);
    const ox = 50 + mix(a.shake, b.shake, w) * Math.sin(2 * Math.PI * 9 * sec);
    const oy = 50 - bounce * hop;
    const place = (points, px, py) => {
      const x = (px - 50) * sx, y = (py - 50) * sy;
      points.push(ox + x * ca - y * sa, oy + x * sa + y * ca);
    };

    const body = [];
    for (let i = 0; i < outlines[0].length; i += 2) place(body, outlines[0][i] + 50, outlines[0][i + 1] + 50);
    const out = [{ color: opaque(face.color), points: body }];

    for (let s = 0; s < a.parts.length; s++) {
      const pa = a.parts[s], pb = b.parts[s];
      if ((!pa && !pb) || (!pa && w <= 0) || (!pb && w >= 1)) continue;
      const qa = outlines[(pa || pb)[0]], qb = outlines[(pb || pa)[0]];
      // A part that only one of the two has grows out of its own center.
      const grow = !pa ? w : !pb ? 1 - w : 1;
      const ma = centerOf(qa), mb = centerOf(qb);
      const mx = mix(ma[0], mb[0], w), my = mix(ma[1], mb[1], w);
      const eye = s >= 2 && s <= 5, pupil = s === 4 || s === 5, lips = s >= 8 && s <= 13;
      const tall = grow * (eye ? 1 - 0.9 * blink : 1) * (lips ? talk : 1);
      const points = [];
      for (let i = 0; i < qa.length; i += 2) {
        place(points,
              mx + (mix(qa[i], qb[i], w) - mx) * grow + (pupil ? lookX : 0),
              my + (mix(qa[i + 1], qb[i + 1], w) - my) * tall + (pupil ? lookY : 0));
      }
      out.push({ color: opaque(mixColor((pa || pb)[1], (pb || pa)[1], w)), points });
    }

    face.emitters.forEach(([sprite, rgb, ex, ey, dx, dy, period, phase, size, pose], i) => {
      const gate = pose < 0 ? 1 : pose === active ? w : 0;
      const shifted = t + phase, slot = Math.floor(shifted / period);
      if (gate <= 0 || noise(slot, 20 + i, 0) < 0.2) return;
      const u = (shifted % period) / period;
      const k = ((gate * size) / 100) * Math.min(1, u * 5, (1 - u) * 4) * (0.75 + 0.5 * noise(slot, 20 + i, 1));
      const x = ex + dx * u + (noise(slot, 20 + i, 2) - 0.5) * 6, y = ey + dy * u * (0.6 + 0.4 * u);
      out.push({ color: opaque(rgb), points: outlines[sprite].map((v, n) => (n % 2 ? y : x) + v * k) });
    });
    return out;
  }
  // --- end flat faces ---

  // A shape is { color: 0xAARRGGBB, points: [x, y, x, y, ...] }.
  function fillShapes(c, shapes) {
    for (const { color, points } of shapes) {
      c.fillStyle = `rgba(${(color >>> 16) & 255},${(color >>> 8) & 255},${color & 255},${(color >>> 24) / 255})`;
      c.beginPath();
      c.moveTo(points[0], points[1]);
      for (let i = 2; i < points.length; i += 2) c.lineTo(points[i], points[i + 1]);
      c.fill();
    }
  }

  let art = null;
  let artLoading = false;
  let animId = null;
  let switchedAt = 0;
  const clockOffset = Math.floor(Math.random() * 1e9); // a different show on every load

  function loadArt() {
    if (unicodeMode || art || artLoading || destroyed) return;
    artLoading = true;
    fetch("/emoji/art.json", { cache: "no-cache" })
      .then((resp) => (resp.ok ? resp.json() : null))
      .then((data) => {
        if (!data || !data.faces || !data.outlines) return;
        art = data;
        emojiWrap.classList.remove("unicode");
        showEmotion(currentEmotion);
      })
      .catch(() => {}) // tried again on the next connection or emotion
      .finally(() => { artLoading = false; });
  }

  function drawFace() {
    const face = art && art.faces[EMOTION_SET.has(currentEmotion) ? currentEmotion : "Neutral"];
    if (!face) return;
    const now = Math.floor(performance.now());
    const scale = faceCanvas.width / (100 + 2 * MARGIN);
    faceCtx.setTransform(1, 0, 0, 1, 0, 0);
    faceCtx.clearRect(0, 0, faceCanvas.width, faceCanvas.height);
    faceCtx.setTransform(scale, 0, 0, scale, MARGIN * scale, MARGIN * scale);
    fillShapes(faceCtx, faceShapes(art.outlines, face, now + clockOffset, now - switchedAt));
  }

  function animate() {
    animId = requestAnimationFrame(animate);
    drawFace();
  }
  function startAnimation() {
    if (animId === null && !unicodeMode) animId = requestAnimationFrame(animate);
  }
  function stopAnimation() {
    if (animId !== null) cancelAnimationFrame(animId);
    animId = null;
  }

  function showEmotion(emo) {
    glyph.textContent = (EMOTION_SET.has(emo) && UNICODE_EMOJI[emo]) || "😐";
    if (!art) return;
    const face = art.faces[EMOTION_SET.has(emo) ? emo : "Neutral"];
    badge.style.setProperty("--color", `#${face.color.toString(16).padStart(6, "0")}`);
    drawFace();
  }

  function hideBadge() {
    cancelPositionRaf();
    badge.classList.remove("visible", "positioned");
    stopAnimation();
  }

  loadArt();

  function applyState(st) {
    if (!st || typeof st !== "object") return;
    const rawConf = typeof st.confidence === "number" && Number.isFinite(st.confidence)
      ? Math.max(0, Math.min(1, st.confidence))
      : 0;
    const pct = Math.round(rawConf * 100);

    if (debugMode) {
      if (st.enabled === false) {
        debugBar.textContent = "Emotion module is disabled (--no-emotion). Restart without --no-emotion to enable.";
      } else if (st.calibrating) {
        debugBar.textContent = `[seq ${st.seq ?? 0}] CALIBRATING NEUTRAL BASELINE — look relaxed at screen...`;
      } else {
        const val = typeof st.valence === "number" && Number.isFinite(st.valence) ? st.valence : 0;
        const aro = typeof st.arousal === "number" && Number.isFinite(st.arousal) ? st.arousal : 0;
        const dbgEmo = typeof st.emotion === "string" && st.emotion ? st.emotion : "-";
        debugBar.textContent =
          `[seq ${st.seq ?? 0}] visible=${st.visible} ${dbgEmo} (${pct}%)` +
          (st.has_va ? ` V=${val.toFixed(2)} A=${aro.toFixed(2)}` : "");
      }
    }

    if (st.enabled === false || !st.visible) {
      hideBadge();
      return;
    }

    const wasVisible = badge.classList.contains("visible");
    const emo = typeof st.emotion === "string" && st.emotion ? st.emotion : "Neutral";
    if (emo !== currentEmotion || !wasVisible) {
      currentEmotion = emo;
      switchedAt = Math.floor(performance.now());
      showEmotion(emo);
      loadArt(); // in case it failed while the connection stayed up
    }
    startAnimation();

    if (showLabel) {
      caption.textContent = `${emo}  ${pct}%`;
    }

    const trackBox = (framedMode && st.framed_box && st.framed_box.valid)
      ? st.framed_box
      : st.box;
    if (
      trackMode &&
      trackBox &&
      trackBox.valid &&
      Number.isFinite(trackBox.x) &&
      Number.isFinite(trackBox.y) &&
      Number.isFinite(trackBox.w) &&
      Number.isFinite(trackBox.h)
    ) {
      const cx = mirrorMode ? (1.0 - trackBox.x) : trackBox.x;
      const offsetX = Math.min(0.92, Math.max(0.08, cx + (trackBox.w * 0.55)));
      const offsetY = Math.min(0.88, Math.max(0.10, trackBox.y - (trackBox.h * 0.42)));
      badge.style.left = `${(offsetX * 100).toFixed(2)}%`;
      badge.style.top = `${(offsetY * 100).toFixed(2)}%`;
      if (!badge.classList.contains("positioned") && positionRafId === null) {
        positionRafId = requestAnimationFrame(() => {
          positionRafId = null;
          if (destroyed || document.hidden || !badge.classList.contains("visible")) return;
          positionRafId = requestAnimationFrame(() => {
            positionRafId = null;
            if (!destroyed && !document.hidden && badge.classList.contains("visible")) {
              badge.classList.add("positioned");
            }
          });
        });
      }
    }

    badge.classList.add("visible");
  }

  function disconnect() {
    connGen += 1;
    if (retryTimer !== null) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    if (es) {
      es.close();
      es = null;
    }
  }

  function connect() {
    if (destroyed || document.hidden) return;
    disconnect();
    const myGen = connGen;
    const src = new EventSource("/api/emotion/events");
    es = src;

    src.onopen = () => {
      if (myGen !== connGen || destroyed || es !== src) { src.close(); return; }
      retryDelayMs = 500;
      loadArt();
    };
    src.onmessage = (ev) => {
      if (myGen !== connGen || destroyed || es !== src) return;
      if (performance.now() < previewUntil) return;
      try { applyState(JSON.parse(ev.data)); } catch {}
    };
    src.onerror = () => {
      if (myGen !== connGen || destroyed || es !== src) return;
      src.close();
      es = null;
      hideBadge();
      if (retryTimer !== null) {
        clearTimeout(retryTimer);
        retryTimer = null;
      }
      const delay = retryDelayMs;
      retryDelayMs = Math.min(5000, retryDelayMs * 2);
      retryTimer = setTimeout(() => {
        retryTimer = null;
        connect();
      }, delay);
    };
  }

  window.addEventListener("online", () => {
    if (destroyed || document.hidden) return;
    retryDelayMs = 500;
    if (!es) connect();
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      hideBadge();
      disconnect();
    } else {
      retryDelayMs = 500;
      connect();
    }
  });

  window.addEventListener("pagehide", (ev) => {
    if (!ev || !ev.persisted) destroyed = true;
    hideBadge();
    disconnect();
  });
  window.addEventListener("pageshow", (ev) => {
    if (ev && ev.persisted && !destroyed && !document.hidden) {
      retryDelayMs = 500;
      connect();
    }
  });

  if (debugMode) {
    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "c" || e.key === "C") {
        fetch("/api/calibrate", { method: "POST" }).catch(() => {});
      } else if (e.key === "0") {
        previewUntil = 0;
        applyState({ enabled: true, visible: false, emotion: currentEmotion, confidence: 0, seq: 0 });
      } else if (e.key >= "1" && e.key <= "8") {
        const emo = EMOTIONS[Number(e.key) - 1];
        previewUntil = performance.now() + 5000;
        applyState({
          enabled: true,
          visible: true,
          emotion: emo,
          confidence: 0.95,
          has_va: false,
          box: { valid: true, x: 0.5, y: 0.5, w: 0.25, h: 0.35 },
          framed_box: { valid: true, x: 0.5, y: 0.42, w: 0.28, h: 0.36 },
          seq: 0
        });
      }
    });
  }

  connect();
})();
</script>
</body>
</html>
)HTML";

} // namespace ofe
