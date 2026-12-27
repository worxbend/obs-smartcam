#pragma once

#include <string_view>

namespace ofe {

// Dedicated OBS Browser Source page for face-tracking & auto-framed camera output (/camera, /frame).
// Supports built-in shapes:
//   ?shape=circle|rounded|fluid|flame|fireball
// Movement-reactive fluid, flame, and fireball masks clip the live auto-framed video AND render
// a 60 FPS GPU-smooth glowing liquid/fire/ember aura directly around the contour (?border=0 to disable aura).
inline constexpr std::string_view kCameraPageHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OBS Auto-Framed Camera</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent !important;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    user-select: none;
  }
  #fx-back, #fx-front {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    display: none;
  }
  #fx-back { z-index: 1; }
  #stage {
    position: relative;
    z-index: 2;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent;
  }
  #fx-front { z-index: 3; }
  #stage.shape-circle {
    clip-path: circle(min(50vw, 50vh) at 50% 50%);
  }
  #cam {
    width: 100%;
    height: 100%;
    display: block;
    object-fit: cover;
    object-position: center center;
    background: transparent;
  }
  #cam.contain {
    object-fit: contain;
  }
  #cam.mirror {
    transform: scaleX(-1);
  }
  #debug-hud {
    position: fixed;
    z-index: 5;
    left: 12px;
    top: 12px;
    padding: 6px 10px;
    border-radius: 8px;
    background: rgba(10, 12, 18, 0.78);
    color: #b8f5c8;
    font-size: 12px;
    font-family: monospace;
    line-height: 1.45;
    white-space: pre-line;
    display: none;
    pointer-events: none;
    border: 1px solid rgba(255, 255, 255, 0.14);
  }
  #debug-hud.show { display: block; }
  #minimap {
    position: fixed;
    z-index: 5;
    right: 12px;
    bottom: 12px;
    width: 176px;
    height: 99px;
    border-radius: 6px;
    background: rgba(10, 12, 18, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.24);
    display: none;
    pointer-events: none;
  }
  #minimap.show { display: block; }
</style>
</head>
<body>
<canvas id="fx-back"></canvas>
<div id="stage">
  <img id="cam" alt="OBS Auto-Framed Camera" />
</div>
<canvas id="fx-front"></canvas>
<div id="debug-hud"></div>
<canvas id="minimap" width="176" height="99"></canvas>
<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const SHAPES = ["", "circle", "rounded", "fluid", "flame", "fireball"];
  const PALETTE_KEYS = ["fire", "blue", "plasma", "emerald", "void"];

  let mirrorMode = params.get("mirror") === "1";
  const containMode = params.get("fit") === "contain";
  let shape = (params.get("shape") || "").toLowerCase();
  if (!SHAPES.includes(shape)) shape = "";

  function parseNum(raw, fallback) {
    if (typeof raw !== "string") return fallback;
    const s = raw.trim();
    if (s === "") return fallback;
    const v = Number(s);
    return Number.isFinite(v) ? v : fallback;
  }
  function clamp(v, lo, hi) {
    if (typeof v !== "number" || Number.isNaN(v)) return lo;
    return v < lo ? lo : v > hi ? hi : v;
  }

  const radiusParam = params.get("radius");
  const debugMode = params.get("debug") === "1";
  const fxSpeed = clamp(parseNum(params.get("speed"), 1.0), 0.05, 5.0);
  const fxWobble = clamp(parseNum(params.get("wobble"), 0.055), 0.0, 0.22);
  const fxIntensity = clamp(parseNum(params.get("intensity"), 1.0), 0.2, 2.5);
  const motionEnabled = params.get("motion") !== "0";
  const motionGain = clamp(parseNum(params.get("motionGain"), 1.0), 0.0, 3.0);
  const borderParam = params.get("border");
  const blobRadiusParam = params.get("blobRadius");

  const defaultPalette = shape === "fluid" ? "blue" : "fire";
  let paletteKey = (params.get("palette") || "").trim().toLowerCase();
  if (!PALETTE_KEYS.includes(paletteKey)) paletteKey = defaultPalette;

  const PALETTES = {
    fire: {
      core: [255, 250, 224],
      inner: [255, 204, 64],
      mid: [255, 102, 20],
      outer: [214, 28, 18],
      glow: [255, 72, 16]
    },
    blue: {
      core: [232, 252, 255],
      inner: [104, 226, 255],
      mid: [36, 134, 255],
      outer: [26, 48, 198],
      glow: [56, 189, 248]
    },
    plasma: {
      core: [255, 238, 255],
      inner: [250, 128, 255],
      mid: [168, 62, 255],
      outer: [88, 22, 196],
      glow: [192, 92, 255]
    },
    emerald: {
      core: [236, 255, 232],
      inner: [110, 255, 152],
      mid: [18, 206, 114],
      outer: [8, 116, 78],
      glow: [52, 211, 153]
    },
    void: {
      core: [244, 240, 255],
      inner: [184, 152, 255],
      mid: [108, 68, 232],
      outer: [52, 24, 136],
      glow: [139, 92, 246]
    }
  };

  function rgba(c, a) {
    return `rgba(${c[0]},${c[1]},${c[2]},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
  }

  const particleGlowCache = new Map();
  function getParticleGlowSprite(key) {
    let spr = particleGlowCache.get(key);
    if (spr) return spr;
    const pal = PALETTES[key] || PALETTES.fire;
    const s = 64;
    const half = s * 0.5;
    const c = document.createElement("canvas");
    c.width = s;
    c.height = s;
    const g = c.getContext("2d");
    const grad = g.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, rgba(pal.core, 1.0));
    grad.addColorStop(0.45, rgba(pal.inner, 0.68));
    grad.addColorStop(1.0, rgba(pal.outer, 0.0));
    g.fillStyle = grad;
    g.fillRect(0, 0, s, s);
    particleGlowCache.set(key, c);
    return c;
  }

  function isDynamicShape(s) {
    return s === "fluid" || s === "flame" || s === "fireball";
  }

  function borderEnabledFor(s) {
    if (borderParam === "0") return false;
    if (borderParam === "1") return true;
    return s === "flame" || s === "fireball";
  }

  function baseRadiusFor(s) {
    // Non-fluid shapes leave breathing room for rising flame tongues & fireball comet tails
    const defaultRadius = s === "fluid" ? (borderEnabledFor(s) ? 0.42 : 0.45) : 0.36;
    return clamp(parseNum(blobRadiusParam, defaultRadius), 0.20, 0.49);
  }

  const stage = document.getElementById("stage");
  const cam = document.getElementById("cam");
  const fxBack = document.getElementById("fx-back");
  const fxFront = document.getElementById("fx-front");
  const backCtx = fxBack.getContext("2d", { alpha: true });
  const frontCtx = fxFront.getContext("2d", { alpha: true });
  const debugHud = document.getElementById("debug-hud");
  const minimap = document.getElementById("minimap");
  const miniCtx = minimap.getContext("2d");

  if (containMode) cam.classList.add("contain");
  if (mirrorMode) cam.classList.add("mirror");

  let cw = 0, ch = 0, dpr = 1;
  function resizeFx() {
    dpr = Math.min(2, window.devicePixelRatio || 1);
    const needFx = isDynamicShape(shape) && borderEnabledFor(shape);
    cw = needFx ? Math.max(1, Math.floor(window.innerWidth * dpr)) : 0;
    ch = needFx ? Math.max(1, Math.floor(window.innerHeight * dpr)) : 0;
    if (fxBack.width !== cw || fxBack.height !== ch) {
      fxBack.width = cw;
      fxBack.height = ch;
    }
    if (fxFront.width !== cw || fxFront.height !== ch) {
      fxFront.width = cw;
      fxFront.height = ch;
    }
  }

  function applyStaticShapeStyles() {
    stage.classList.toggle("shape-circle", shape === "circle");
    if (!isDynamicShape(shape)) {
      stage.style.clipPath = "";
      fxBack.style.display = "none";
      fxFront.style.display = "none";
    } else {
      const showFx = borderEnabledFor(shape);
      fxBack.style.display = showFx ? "block" : "none";
      fxFront.style.display = showFx ? "block" : "none";
    }
    resizeFx();
    if (shape === "rounded") {
      const px = clamp(parseNum(radiusParam, 24), 0, 4096);
      stage.style.borderRadius = px + "px";
    } else if (!shape && radiusParam !== null && radiusParam !== "") {
      const px = clamp(parseNum(radiusParam, 0), 0, 4096);
      stage.style.borderRadius = px > 0 ? (px + "px") : "";
    } else {
      stage.style.borderRadius = "";
    }
  }
  applyStaticShapeStyles();
  window.addEventListener("resize", resizeFx);

  if (debugMode) {
    debugHud.classList.add("show");
    minimap.classList.add("show");
    debugHud.textContent = "Connecting to /video ...";
  }

  let destroyed = false;
  let cameraEnabled = true;
  let sawCameraStatus = false;
  let streamTimer = null;
  let streamDelayMs = 500;
  let streamActive = false;
  let streamGen = 0;
  let expectedSrc = "";

  function stopStream() {
    streamGen += 1;
    expectedSrc = "";
    if (streamTimer !== null) {
      clearTimeout(streamTimer);
      streamTimer = null;
    }
    streamActive = false;
    cam.onload = null;
    cam.onerror = null;
    cam.onabort = null;
    cam.src = "";
    cam.removeAttribute("src");
  }

  function scheduleStreamRetry(myGen) {
    if (destroyed || document.hidden || !cameraEnabled || myGen !== streamGen || cam.getAttribute("src") !== expectedSrc) return;
    streamActive = false;
    if (streamTimer !== null) return;
    const delay = streamDelayMs;
    streamDelayMs = Math.min(3000, streamDelayMs * 2);
    streamTimer = setTimeout(() => {
      streamTimer = null;
      if (myGen !== streamGen || destroyed || document.hidden || !cameraEnabled) return;
      startStream();
    }, delay);
  }

  // /all cannot measure the picture itself, as it runs no script.
  function shareAspectWithAllPage() {
    if (!cam.naturalWidth || !cam.naturalHeight) return;
    try {
      const stage = window.frameElement && window.frameElement.parentElement;
      if (stage && stage.id === "all-stage") {
        stage.style.setProperty("--ratio", cam.naturalWidth / cam.naturalHeight);
      }
    } catch {
      // Embedded in a page of another origin.
    }
  }

  function startStream(forceRestart = false) {
    if (destroyed || document.hidden || !cameraEnabled) return;
    if (streamActive && !forceRestart) return;
    if (forceRestart) {
      stopStream();
    } else if (streamTimer !== null) {
      clearTimeout(streamTimer);
      streamTimer = null;
    }
    streamGen += 1;
    const myGen = streamGen;
    const nextSrc = "/video?t=" + Date.now() + "-" + myGen;
    expectedSrc = nextSrc;
    streamActive = true;
    cam.onload = () => {
      if (destroyed || document.hidden || myGen !== streamGen || cam.getAttribute("src") !== expectedSrc) return;
      streamDelayMs = 500;
      shareAspectWithAllPage();
    };
    const onStreamFail = () => scheduleStreamRetry(myGen);
    cam.onerror = onStreamFail;
    cam.onabort = onStreamFail;
    cam.src = nextSrc;
  }

  window.addEventListener("online", () => {
    if (destroyed || document.hidden) return;
    if (cameraEnabled) {
      streamDelayMs = 500;
      startStream(true);
      sseHadError = false;
    }
    if (!es) {
      sseDelayMs = 500;
      connectSse();
    }
  });

  // Movement-reactive fluid / flame / fireball physics & VFX engine
  const fluidModes = [
    { n: 2, amp: 0.42, freq: 0.72, phase: 0.3 },
    { n: 3, amp: 0.30, freq: -1.13, phase: 1.7 },
    { n: 4, amp: 0.16, freq: 1.61, phase: 3.1 },
    { n: 5, amp: 0.08, freq: -2.07, phase: 4.8 },
    { n: 6, amp: 0.04, freq: 2.53, phase: 1.1 }
  ];

  const phys = {
    rawVx: 0, rawVy: 0, rawEnergy: 0,
    vx: 0, vy: 0, energy: 0, surge: 0,
    sloshX: 0, sloshY: 0, sloshVx: 0, sloshVy: 0,
    lastMotionTs: 0,
    prevFaceValid: false, prevFaceX: 0.5, prevFaceY: 0.5, prevFaceTs: 0
  };

  const MAX_PARTICLES = 130;
  const particles = [];

  function spawnParticle(x, y, vx, vy, size, life, kind) {
    if (particles.length >= MAX_PARTICLES) particles.shift();
    particles.push({ x, y, vx, vy, size, age: 0, life, kind, seed: Math.random() * 6.283 });
  }

  function fbm(a, t) {
    return (
      0.52 * Math.sin(a * 3.0 + t * 2.7 + 0.4) +
      0.28 * Math.sin(a * 5.0 - t * 4.3 + 1.9) +
      0.14 * Math.sin(a * 8.0 + t * 6.1 + 3.2) +
      0.06 * Math.sin(a * 13.0 - t * 8.9 + 5.1)
    );
  }

  function evalContourRadius(theta, r0, t, act, speed, moveAngle) {
    const ct = Math.cos(theta);
    const st = Math.sin(theta);

    if (shape === "fluid") {
      let delta = 0.0;
      for (let m = 0; m < fluidModes.length; m++) {
        const md = fluidModes[m];
        delta += md.amp * Math.sin(md.n * theta + t * md.freq + md.phase);
      }
      const sloshDot = ct * phys.sloshX + st * phys.sloshY;
      const quadSlosh = (sloshDot * sloshDot - 0.35 * (phys.sloshX * phys.sloshX + phys.sloshY * phys.sloshY)) * 0.22;
      const ripple = act * 0.032 * Math.sin(8.0 * theta - t * 6.8 + sloshDot * 5.0);
      const effWobble = fxWobble * (1.0 + act * 0.85);
      return r0 * (1.0 + effWobble * delta - sloshDot * 0.12 + quadSlosh + ripple);
    }

    if (shape === "flame") {
      const windX = -phys.vx * 0.85;
      const windY = -1.0 - phys.vy * 0.35;
      const windLen = Math.hypot(windX, windY) || 1.0;
      const wx = windX / windLen;
      const wy = windY / windLen;
      const windUp = Math.max(0.0, ct * wx + st * wy);
      const crown = Math.pow(windUp, 1.55);

      const turb = fbm(theta - wx * 0.45, t * (1.55 + act * 1.15));
      const tongue = Math.pow(Math.max(0.0, 0.5 + 0.5 * Math.sin(theta * 4.0 + Math.sin(t * 2.4) * 1.2 - t * 3.1)), 1.6);
      const sideFlicker = 0.03 * (1.0 + act * 1.0) * fbm(theta * 2.0 + 1.4, t * 2.1);
      const rise = crown * (0.14 + 0.17 * act + 0.10 * phys.surge) * fxIntensity * (0.62 + 0.55 * tongue + 0.32 * turb);
      return r0 * (1.0 + 0.015 * Math.sin(t * 2.6) + 0.025 * phys.surge + sideFlicker + rise);
    }

    // fireball
    const tailAngle = moveAngle + Math.PI;
    const tailAlign = speed > 0.02 ? Math.max(0.0, Math.cos(theta - tailAngle)) : 0.0;
    const leadAlign = speed > 0.02 ? Math.max(0.0, Math.cos(theta - moveAngle)) : 0.0;
    const tailStreak = Math.pow(tailAlign, 2.1) * Math.min(1.0, speed * 1.15) * (0.24 + 0.14 * phys.surge) * fxIntensity;
    const bowCompress = Math.pow(leadAlign, 2.0) * Math.min(0.07, speed * 0.055);
    const coronaTurb = fbm(theta, t * (1.9 + act * 1.4));
    const spikes = Math.pow(Math.max(0.0, 0.5 + 0.5 * Math.sin(theta * 6.0 - t * 4.5 + coronaTurb * 1.6)), 2.2);
    const radialFire = (0.055 + 0.095 * act + 0.08 * phys.surge) * fxIntensity * (0.45 + 0.55 * spikes + 0.35 * coronaTurb);
    const tailFlicker = tailStreak * (0.74 + 0.42 * Math.sin(theta * 7.0 - t * 7.5 + coronaTurb * 2.0));
    return r0 * (1.0 + 0.018 * phys.surge - bowCompress + radialFire + tailFlicker);
  }

  function traceContour(c, pts) {
    c.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (i === 0) c.moveTo(p.x, p.y);
      else c.lineTo(p.x, p.y);
    }
    c.closePath();
  }

  function drawFireTongues(c, pts, r0, t, act, speed, pal) {
    const count = shape === "fireball" ? 32 : 24;
    const windX = -phys.vx * 0.95;
    const windY = shape === "flame" ? (-1.05 - phys.vy * 0.45) : (-0.38 - phys.vy * 0.95);

    c.save();
    c.globalCompositeOperation = "lighter";

    for (let k = 0; k < count; k++) {
      const i = Math.floor((k * pts.length) / count);
      const p = pts[i];
      const nx = Math.cos(p.theta);
      const ny = Math.sin(p.theta);

      let weight = 1.0;
      if (shape === "flame") {
        weight = 0.25 + 1.05 * Math.pow(Math.max(0.0, -ny), 1.1);
      } else {
        const tailDot = speed > 0.02 ? Math.max(0.0, -(nx * phys.vx + ny * phys.vy) / Math.max(0.15, speed)) : 0.0;
        weight = 0.58 + 0.95 * Math.pow(tailDot, 1.5) * Math.min(1.0, speed * 1.2);
      }

      const flicker = 0.55 + 0.45 * Math.sin(p.theta * 5.0 + t * 5.8 + i * 1.7) * Math.cos(t * 3.1 - i * 0.9);
      const len = r0 * (0.17 + 0.25 * act + 0.16 * phys.surge) * fxIntensity * weight * flicker;
      if (len < 3) continue;

      const baseHalf = r0 * (0.088 + 0.035 * flicker);
      const tx = -ny;
      const ty = nx;
      const dirX = nx * (shape === "fireball" ? 0.65 : 0.42) + windX * (shape === "fireball" ? 0.75 : 0.95);
      const dirY = ny * (shape === "fireball" ? 0.65 : 0.42) + windY * (shape === "fireball" ? 0.75 : 0.95);
      const dLen = Math.hypot(dirX, dirY) || 1.0;
      const ux = dirX / dLen;
      const uy = dirY / dLen;

      const sway = Math.sin(t * 7.2 + i * 2.3) * len * 0.22;
      const tipX = p.x + ux * len + tx * sway;
      const tipY = p.y + uy * len + ty * sway;
      const midX = p.x + ux * len * 0.52 - tx * sway * 0.4;
      const midY = p.y + uy * len * 0.52 - ty * sway * 0.4;

      const grad = c.createLinearGradient(p.x, p.y, tipX, tipY);
      grad.addColorStop(0.0, rgba(pal.core, 0.45 + 0.25 * act));
      grad.addColorStop(0.3, rgba(pal.inner, 0.58 + 0.2 * act));
      grad.addColorStop(0.7, rgba(pal.mid, 0.34 + 0.16 * act));
      grad.addColorStop(1.0, rgba(pal.outer, 0.0));

      c.fillStyle = grad;
      c.beginPath();
      c.moveTo(p.x - tx * baseHalf, p.y - ty * baseHalf);
      c.quadraticCurveTo(midX - tx * baseHalf * 0.55, midY - ty * baseHalf * 0.55, tipX, tipY);
      c.quadraticCurveTo(midX + tx * baseHalf * 0.55, midY + ty * baseHalf * 0.55, p.x + tx * baseHalf, p.y + ty * baseHalf);
      c.closePath();
      c.fill();
    }
    c.restore();
  }

  function updateAndDrawParticles(c, pts, r0, dt, t, act, pal, canSpawn = true) {
    if (canSpawn) {
      const baseRate = shape === "fluid" ? (5 + act * 24) : (24 + act * 68 + phys.surge * 85);
      const toSpawn = Math.floor(baseRate * dt) + (Math.random() < (baseRate * dt) % 1 ? 1 : 0);

      for (let s = 0; s < toSpawn; s++) {
        const p = pts[Math.floor(Math.random() * pts.length)];
        const nx = Math.cos(p.theta);
        const ny = Math.sin(p.theta);
        if (shape === "flame" && ny > 0.45 && Math.random() < 0.72) continue;

        const outSpd = r0 * (0.26 + Math.random() * 0.52 + act * 0.72 + phys.surge * 0.65);
        const windVx = -phys.vx * r0 * (1.15 + Math.random() * 0.85);
        const windVy = (shape === "flame" ? -r0 * (0.82 + Math.random() * 0.68) : -r0 * 0.24) - phys.vy * r0 * 1.05;
        const vx = nx * outSpd * (shape === "fireball" ? 0.9 : 0.45) + windVx;
        const vy = ny * outSpd * (shape === "fireball" ? 0.9 : 0.45) + windVy;
        const sz = (shape === "fluid" ? (2.0 + Math.random() * 3.2) : (1.8 + Math.random() * 4.0)) * dpr * (0.8 + 0.4 * fxIntensity);
        const life = 0.4 + Math.random() * (shape === "fluid" ? 0.52 : 0.74);
        spawnParticle(p.x, p.y, vx, vy, sz, life, shape === "fluid" ? "drop" : "ember");
      }
    }

    if (particles.length === 0) return;

    const glowSprite = getParticleGlowSprite(paletteKey);
    c.save();
    c.globalCompositeOperation = "lighter";
    for (let i = particles.length - 1; i >= 0; i--) {
      const pt = particles[i];
      pt.age += dt;
      if (pt.age >= pt.life) {
        particles.splice(i, 1);
        continue;
      }
      const k = pt.age / pt.life;
      const drag = Math.exp(-dt * (pt.kind === "drop" ? 2.4 : 1.3));
      pt.vx = pt.vx * drag + Math.sin(t * 6.0 + pt.seed) * r0 * 0.35 * dt - phys.vx * r0 * 0.8 * dt;
      pt.vy = pt.vy * drag + (pt.kind === "ember" ? -r0 * 0.55 * dt : 0) - phys.vy * r0 * 0.6 * dt;
      pt.x += pt.vx * dt;
      pt.y += pt.vy * dt;

      const alpha = Math.sin(Math.min(1, k * 4.0) * Math.PI * 0.5) * Math.pow(1.0 - k, 1.35);
      const rad = Math.max(0.8, pt.size * (1.0 - k * 0.65));
      const tailX = pt.x - pt.vx * 0.032;
      const tailY = pt.y - pt.vy * 0.032;

      c.globalAlpha = 1.0;
      c.strokeStyle = rgba(k < 0.35 ? pal.core : (k < 0.7 ? pal.inner : pal.mid), alpha * 0.9);
      c.lineWidth = rad * 0.95;
      c.lineCap = "round";
      c.beginPath();
      c.moveTo(tailX, tailY);
      c.lineTo(pt.x, pt.y);
      c.stroke();

      const gr = rad * 2.3;
      c.globalAlpha = alpha;
      c.drawImage(glowSprite, pt.x - gr, pt.y - gr, gr * 2, gr * 2);
    }
    c.restore();
  }

  let fxRaf = null;
  let fxLastTs = performance.now();
  let fxPhase = 0.0;

  function drawDynamicMask(now) {
    fxRaf = null;
    const dt = Math.min(0.05, Math.max(0.001, (now - fxLastTs) * 0.001));
    fxLastTs = now;

    // Decay stale SSE motion samples when framing updates pause
    if (phys.lastMotionTs > 0 && now - phys.lastMotionTs > 450) {
      const dec = Math.exp(-dt * 6.5);
      phys.rawVx *= dec;
      phys.rawVy *= dec;
      phys.rawEnergy *= dec;
      if (phys.rawEnergy < 0.001 && Math.abs(phys.rawVx) < 0.001 && Math.abs(phys.rawVy) < 0.001) {
        phys.rawVx = 0;
        phys.rawVy = 0;
        phys.rawEnergy = 0;
      }
      if (now - phys.lastMotionTs > 1000) {
        phys.prevFaceValid = false;
      }
    }

    // Smooth movement physics
    const prevE = phys.energy;
    const aVel = 1.0 - Math.exp(-dt / 0.075);
    const aE = 1.0 - Math.exp(-dt / (phys.rawEnergy > phys.energy ? 0.055 : 0.28));
    phys.vx += (phys.rawVx - phys.vx) * aVel;
    phys.vy += (phys.rawVy - phys.vy) * aVel;
    phys.energy += (phys.rawEnergy - phys.energy) * aE;
    phys.surge = Math.min(1.4, phys.surge * Math.exp(-dt / 0.32) + Math.max(0.0, phys.energy - prevE) * 2.8);

    // Fluid spring slosh
    phys.sloshVx += ((phys.vx * 0.9 - phys.sloshX) * 28.0 - phys.sloshVx * 6.2) * dt;
    phys.sloshVy += ((phys.vy * 0.9 - phys.sloshY) * 28.0 - phys.sloshVy * 6.2) * dt;
    phys.sloshX = Math.max(-1.0, Math.min(1.0, phys.sloshX + phys.sloshVx * dt));
    phys.sloshY = Math.max(-1.0, Math.min(1.0, phys.sloshY + phys.sloshVy * dt));

    const act = Math.min(1.35, phys.energy);
    const speed = Math.hypot(phys.vx, phys.vy);
    const moveAngle = Math.atan2(phys.vy, phys.vx);
    fxPhase += dt * fxSpeed * (1.0 + act * 1.15);

    const sw = Math.max(1, stage.clientWidth);
    const sh = Math.max(1, stage.clientHeight);
    const cxCss = sw * 0.5;
    const cyCss = sh * (shape === "flame" ? 0.54 : 0.5);
    const r0Css = Math.min(sw, sh) * baseRadiusFor(shape);
    const showBorder = borderEnabledFor(shape);
    const steps = 112;
    const clipPts = new Array(steps);
    const canvasPts = showBorder ? new Array(steps) : null;

    for (let i = 0; i < steps; i++) {
      const theta = (i / steps) * Math.PI * 2;
      const rCss = evalContourRadius(theta, r0Css, fxPhase, act, speed, moveAngle);
      const xCss = cxCss + Math.cos(theta) * rCss;
      const yCss = cyCss + Math.sin(theta) * rCss;
      clipPts[i] = `${((xCss / sw) * 100.0).toFixed(2)}% ${((yCss / sh) * 100.0).toFixed(2)}%`;
      if (canvasPts) {
        canvasPts[i] = { theta, r: rCss * dpr, x: xCss * dpr, y: yCss * dpr };
      }
    }
    stage.style.clipPath = `polygon(${clipPts.join(",")})`;

    if (showBorder) {
      const pal = PALETTES[paletteKey] || PALETTES.fire;
      const cx = cxCss * dpr;
      const cy = cyCss * dpr;
      const r0 = r0Css * dpr;

      // Back canvas: outer atmospheric fire/liquid bloom & licking outer flame tongues behind webcam edge
      backCtx.clearRect(0, 0, cw, ch);
      backCtx.save();
      backCtx.globalCompositeOperation = "lighter";
      const bloomR = r0 * (1.46 + 0.26 * act);
      const bg = backCtx.createRadialGradient(cx, cy, r0 * 0.72, cx, cy, bloomR);
      bg.addColorStop(0.0, rgba(pal.inner, (shape === "fluid" ? 0.25 : 0.55) * fxIntensity));
      bg.addColorStop(0.45, rgba(pal.mid, (shape === "fluid" ? 0.18 : 0.42) * fxIntensity));
      bg.addColorStop(0.8, rgba(pal.outer, (shape === "fluid" ? 0.08 : 0.18) * fxIntensity));
      bg.addColorStop(1.0, rgba(pal.outer, 0.0));
      backCtx.fillStyle = bg;
      backCtx.beginPath();
      backCtx.arc(cx, cy, bloomR, 0, Math.PI * 2);
      backCtx.fill();
      backCtx.restore();

      if (shape !== "fluid") {
        drawFireTongues(backCtx, canvasPts, r0, fxPhase, act, speed, pal);
      }

      // Front canvas: seamless glowing rim overlapping polygon seam + bow-shock + flying sparks/embers
      frontCtx.clearRect(0, 0, cw, ch);
      frontCtx.save();
      frontCtx.globalCompositeOperation = "lighter";
      frontCtx.shadowBlur = 0;
      frontCtx.lineJoin = "round";
      frontCtx.lineCap = "round";

      traceContour(frontCtx, canvasPts);
      const isFluid = shape === "fluid";
      const auraScale = (1.0 + 0.45 * act) * dpr * fxIntensity;
      frontCtx.strokeStyle = rgba(pal.glow, isFluid ? 0.14 : 0.20);
      frontCtx.lineWidth = (isFluid ? 22 : 28) * auraScale;
      frontCtx.stroke();

      frontCtx.strokeStyle = rgba(pal.glow, isFluid ? 0.24 : 0.34);
      frontCtx.lineWidth = (isFluid ? 13 : 17) * auraScale;
      frontCtx.stroke();

      frontCtx.strokeStyle = rgba(pal.mid, isFluid ? 0.56 : 0.72);
      frontCtx.lineWidth = (isFluid ? 6.5 : 9.5) * dpr * fxIntensity;
      frontCtx.stroke();

      frontCtx.strokeStyle = rgba(pal.inner, 0.86);
      frontCtx.lineWidth = (isFluid ? 3.2 : 4.6) * dpr * fxIntensity;
      frontCtx.stroke();

      frontCtx.strokeStyle = rgba(pal.core, 0.92);
      frontCtx.lineWidth = (isFluid ? 1.5 : 2.0) * dpr;
      frontCtx.stroke();

      if (shape === "fireball" && speed > 0.14) {
        frontCtx.strokeStyle = rgba(pal.glow, Math.min(0.32, speed * 0.35));
        frontCtx.lineWidth = (10 + speed * 8) * dpr;
        frontCtx.beginPath();
        frontCtx.arc(cx, cy, r0 * 0.98, moveAngle - 0.68, moveAngle + 0.68);
        frontCtx.stroke();

        frontCtx.strokeStyle = rgba(pal.core, Math.min(0.8, speed * 0.8));
        frontCtx.lineWidth = (3.5 + speed * 4) * dpr;
        frontCtx.stroke();
      }
      frontCtx.restore();

      updateAndDrawParticles(frontCtx, canvasPts, r0, dt, fxPhase, act, pal, true);
    }

    if (!document.hidden && !destroyed && isDynamicShape(shape)) {
      fxRaf = requestAnimationFrame(drawDynamicMask);
    } else {
      fxRaf = null;
    }
  }

  function startDynamicMask() {
    if (!isDynamicShape(shape) || fxRaf !== null || destroyed || document.hidden) return;
    fxLastTs = performance.now();
    fxRaf = requestAnimationFrame(drawDynamicMask);
  }
  function stopDynamicMask() {
    if (fxRaf !== null) {
      cancelAnimationFrame(fxRaf);
      fxRaf = null;
    }
  }

  // Framing SSE channel (keeps /video recovery active across server restarts; data gated by needsFramingData)
  let es = null;
  let connGen = 0;
  let sseRetryTimer = null;
  let sseDelayMs = 500;
  let sseHadError = false;

  function needsFramingData() {
    return debugMode || (isDynamicShape(shape) && motionEnabled);
  }

  function renderMinimap(st) {
    const mw = minimap.width;
    const mh = minimap.height;
    miniCtx.clearRect(0, 0, mw, mh);

    miniCtx.strokeStyle = "rgba(255,255,255,0.14)";
    miniCtx.lineWidth = 1;
    miniCtx.strokeRect(0.5, 0.5, mw - 1, mh - 1);

    if (
      st.face &&
      st.face.valid &&
      Number.isFinite(st.face.x) &&
      Number.isFinite(st.face.y) &&
      Number.isFinite(st.face.w) &&
      Number.isFinite(st.face.h)
    ) {
      const fx = mirrorMode ? (1.0 - st.face.x) : st.face.x;
      const bx = (fx - st.face.w * 0.5) * mw;
      const by = (st.face.y - st.face.h * 0.5) * mh;
      miniCtx.strokeStyle = "#38bdf8";
      miniCtx.lineWidth = 1.5;
      miniCtx.strokeRect(bx, by, st.face.w * mw, st.face.h * mh);
    }

    if (
      st.crop &&
      Number.isFinite(st.crop.x) &&
      Number.isFinite(st.crop.y) &&
      Number.isFinite(st.crop.w) &&
      Number.isFinite(st.crop.h)
    ) {
      const cx = mirrorMode ? (1.0 - (st.crop.x + st.crop.w)) : st.crop.x;
      const rx = cx * mw;
      const ry = st.crop.y * mh;
      const rw = st.crop.w * mw;
      const rh = st.crop.h * mh;
      miniCtx.strokeStyle = st.tracking ? "#4ade80" : (st.holding ? "#facc15" : "#94a3b8");
      miniCtx.lineWidth = 2;
      miniCtx.strokeRect(rx + 1, ry + 1, Math.max(2, rw - 2), Math.max(2, rh - 2));
    }
  }

  function resetMotionInput() {
    phys.rawVx = 0;
    phys.rawVy = 0;
    phys.rawEnergy = 0;
    phys.lastMotionTs = 0;
    phys.prevFaceValid = false;
  }

  function resetPhysicsState() {
    resetMotionInput();
    phys.vx = 0;
    phys.vy = 0;
    phys.energy = 0;
    phys.surge = 0;
    phys.sloshX = 0;
    phys.sloshY = 0;
    phys.sloshVx = 0;
    phys.sloshVy = 0;
  }

  function syncCameraEnabled(flag) {
    if (flag === false) {
      cameraEnabled = false;
      stopStream();
      if (debugMode) {
        debugHud.textContent = "Camera streaming is disabled (--no-camera).";
        miniCtx.clearRect(0, 0, minimap.width, minimap.height);
      }
    } else if (flag === true && !cameraEnabled) {
      cameraEnabled = true;
      streamDelayMs = 500;
      startStream(true);
    }
  }

  function applyFraming(st) {
    if (!st || typeof st !== "object") return;

    if (motionEnabled) {
      if (st.motion && typeof st.motion.energy === "number" && Number.isFinite(st.motion.energy)) {
        const signX = mirrorMode ? -1 : 1;
        const mvx = typeof st.motion.vx === "number" && Number.isFinite(st.motion.vx) ? st.motion.vx : 0;
        const mvy = typeof st.motion.vy === "number" && Number.isFinite(st.motion.vy) ? st.motion.vy : 0;
        phys.rawVx = clamp(mvx * signX * motionGain, -1.5, 1.5);
        phys.rawVy = clamp(mvy * motionGain, -1.5, 1.5);
        phys.rawEnergy = clamp(st.motion.energy * motionGain, 0.0, 1.2);
        phys.lastMotionTs = performance.now();
        phys.prevFaceValid = false;
      } else if (st.face && st.face.valid && Number.isFinite(st.face.x) && Number.isFinite(st.face.y)) {
        const now = performance.now();
        if (phys.prevFaceValid && now > phys.prevFaceTs) {
          const dt = Math.max(0.01, (now - phys.prevFaceTs) * 0.001);
          const signX = mirrorMode ? -1 : 1;
          const rvx = Math.tanh(((st.face.x - phys.prevFaceX) / dt) * 1.4) * signX;
          const rvy = Math.tanh(((st.face.y - phys.prevFaceY) / dt) * 1.4);
          phys.rawVx = clamp(rvx * motionGain, -1.5, 1.5);
          phys.rawVy = clamp(rvy * motionGain, -1.5, 1.5);
          phys.rawEnergy = clamp(Math.hypot(rvx, rvy) * motionGain, 0.0, 1.2);
        }
        phys.prevFaceValid = true;
        phys.prevFaceX = st.face.x;
        phys.prevFaceY = st.face.y;
        phys.prevFaceTs = now;
        phys.lastMotionTs = now;
      } else {
        resetMotionInput();
      }
    }

    if (!debugMode) return;
    if (st.camera_enabled === false) {
      debugHud.textContent = "Camera streaming is disabled (--no-camera).";
      miniCtx.clearRect(0, 0, minimap.width, minimap.height);
      return;
    }
    const modeTxt = !st.auto_frame ? "UNCROPPED" : (st.tracking ? "TRACKING" : (st.holding ? "HOLD" : "WIDE"));
    const safeZoom = typeof st.zoom === "number" && Number.isFinite(st.zoom) ? st.zoom : 1.0;
    const zoomTxt = safeZoom.toFixed(2) + "x";
    const resTxt = (cam.naturalWidth && cam.naturalHeight) ? `${cam.naturalWidth}x${cam.naturalHeight}` : "...";
    const safeMotionEnergy =
      st.motion && typeof st.motion.energy === "number" && Number.isFinite(st.motion.energy)
        ? st.motion.energy
        : 0;
    const mTxt = st.motion ? ` | motion=${safeMotionEnergy.toFixed(2)}` : "";
    debugHud.textContent =
      `FRAME: ${modeTxt} | zoom=${zoomTxt} | out=${resTxt} | shape=${shape || "rect"}${mTxt}\n` +
      `keys: r recenter · m mirror · s shape · p palette`;
    renderMinimap(st);
  }

  function disconnectSse() {
    connGen += 1;
    if (sseRetryTimer !== null) {
      clearTimeout(sseRetryTimer);
      sseRetryTimer = null;
    }
    if (es) {
      es.close();
      es = null;
    }
    resetMotionInput();
  }

  function connectSse() {
    if (destroyed || document.hidden) return;
    disconnectSse();
    const myGen = connGen;

    const src = new EventSource("/api/framing/events");
    es = src;
    src.onopen = () => {
      if (myGen !== connGen || destroyed || es !== src) { src.close(); return; }
      sseDelayMs = 500;
      sawCameraStatus = false;
      if (sseHadError) {
        sseHadError = false;
        if (cameraEnabled) {
          streamDelayMs = 500;
          startStream(true);
        }
      }
    };
    src.onmessage = (ev) => {
      if (myGen !== connGen || destroyed || es !== src) return;
      if (sawCameraStatus) {
        if (!needsFramingData()) return;
      }
      try {
        const st = JSON.parse(ev.data);
        if (!st || typeof st !== "object") return;
        sawCameraStatus = true;
        if (typeof st.camera_enabled === "boolean") {
          syncCameraEnabled(st.camera_enabled);
        }
        if (!needsFramingData()) return;
        applyFraming(st);
      } catch {}
    };
    src.onerror = () => {
      if (myGen !== connGen || destroyed || es !== src) return;
      src.close();
      es = null;
      sseHadError = true;
      resetMotionInput();
      if (sseRetryTimer !== null) {
        clearTimeout(sseRetryTimer);
        sseRetryTimer = null;
      }
      const delay = sseDelayMs;
      sseDelayMs = Math.min(5000, sseDelayMs * 2);
      sseRetryTimer = setTimeout(() => { sseRetryTimer = null; connectSse(); }, delay);
    };
  }

  function clearFxCanvases() {
    if (cw > 0 && ch > 0) {
      backCtx.clearRect(0, 0, cw, ch);
      frontCtx.clearRect(0, 0, cw, ch);
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      sseHadError = false;
      stopStream();
      stopDynamicMask();
      particles.length = 0;
      clearFxCanvases();
      resetPhysicsState();
      disconnectSse();
    } else {
      streamDelayMs = 500;
      sseDelayMs = 500;
      resizeFx();
      startStream();
      startDynamicMask();
      connectSse();
    }
  });

  window.addEventListener("pagehide", (ev) => {
    if (!ev || !ev.persisted) destroyed = true;
    sseHadError = false;
    stopStream();
    stopDynamicMask();
    particles.length = 0;
    clearFxCanvases();
    resetPhysicsState();
    disconnectSse();
  });
  window.addEventListener("pageshow", (ev) => {
    if (ev && ev.persisted && !destroyed && !document.hidden) {
      streamDelayMs = 500;
      sseDelayMs = 500;
      resizeFx();
      startStream();
      startDynamicMask();
      connectSse();
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "r" || e.key === "R") {
      fetch("/api/framing/reset", { method: "POST" }).catch(() => {});
    } else if (e.key === "m" || e.key === "M") {
      mirrorMode = !mirrorMode;
      cam.classList.toggle("mirror", mirrorMode);
      phys.rawVx = -phys.rawVx;
    } else if (e.key === "s" || e.key === "S") {
      shape = SHAPES[(SHAPES.indexOf(shape) + 1) % SHAPES.length];
      particles.length = 0;
      applyStaticShapeStyles();
      if (isDynamicShape(shape)) {
        startDynamicMask();
        if (!es && sseRetryTimer === null) connectSse();
      } else {
        stopDynamicMask();
        resetPhysicsState();
      }
    } else if (e.key === "p" || e.key === "P") {
      paletteKey = PALETTE_KEYS[(PALETTE_KEYS.indexOf(paletteKey) + 1) % PALETTE_KEYS.length];
    }
  });

  startStream();
  startDynamicMask();
  connectSse();
})();
</script>
</body>
</html>
)HTML";

} // namespace ofe
