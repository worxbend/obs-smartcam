#pragma once

#include <string_view>

namespace ofe {

// Hand gesture reactions page (/reactions): flat animated shapes on a transparent canvas, idle when
// nothing plays. The art comes from /emoji/art.json. Supports ?framed=1 (over /camera), ?mirror=1, ?debug=1.
inline constexpr std::string_view kReactionsPageHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OBS Gesture Reactions</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent !important;
    font-family: system-ui, sans-serif;
    user-select: none;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
  }
  #debug-hud {
    position: fixed;
    left: 12px;
    bottom: 12px;
    padding: 8px 12px;
    border-radius: 10px;
    background: rgba(10, 12, 18, 0.78);
    color: #dbeafe;
    font-size: 12px;
    font-family: monospace;
    line-height: 1.5;
    white-space: pre-line;
    display: none;
    border: 1px solid rgba(255, 255, 255, 0.16);
    min-width: 300px;
  }
  #debug-hud.show { display: block; }
  #hold-bar-wrap {
    margin-top: 6px;
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.14);
    overflow: hidden;
  }
  #hold-bar {
    width: 0%;
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #4ade80);
    transition: width 60ms linear;
  }
</style>
</head>
<body>
<canvas id="fx"></canvas>
<div id="debug-hud">
  <div id="debug-txt">Connecting to /api/reactions/events ...</div>
  <div id="hold-bar-wrap"><div id="hold-bar"></div></div>
</div>
<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const debugMode = params.get("debug") === "1";
  const mirrorMode = params.get("mirror") === "1";
  const framedMode = params.get("framed") === "1"; // the hand's place in the auto-framed picture

  const canvas = document.getElementById("fx");
  const ctx = canvas.getContext("2d", { alpha: true });
  const debugHud = document.getElementById("debug-hud");
  const debugTxt = document.getElementById("debug-txt");
  const holdBar = document.getElementById("hold-bar");

  if (debugMode) debugHud.classList.add("show");

  function resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(window.innerWidth * dpr));
    canvas.height = Math.max(1, Math.round(window.innerHeight * dpr));
  }
  resize();
  window.addEventListener("resize", resize);

  const clamp = (v, lo, hi) => (typeof v !== "number" || Number.isNaN(v) ? lo : v < lo ? lo : v > hi ? hi : v);

  // --- flat reactions: keep in step with src/overlay/flat_reaction.cpp ---
  // Everything is measured in units of 1/100 of the picture's height. A paint is 0xAARRGGBB, or
  // [top, bottom] for a gradient from the shape's top to its bottom.
  const TAU = Math.PI * 2;
  const FADE = 0.5;
  const WHITE = 0xffffffff;
  const TONES = [[0xffff6b8b, 0xfff0285f], [0xffffcf4a, 0xffff9620], [0xff4fdcf5, 0xff1597ea],
                 [0xffa78bfa, 0xff6d3df0], [0xff4be3ab, 0xff0fae7f], [0xffff9ad5, 0xffe0379a]];
  const HEART_TONES = [[0xffff6b8b, 0xfff0285f], [0xffff9ad5, 0xffe0379a], [0xffff8f70, 0xfff2413f], [0xffc79bff, 0xff8b45f0]];
  const GOLD = [0xffffe08a, 0xffffb02e];
  const BODY = 0, DOT = 1, HEART = 2; // shared outlines
  let art = null;

  // Same formula as art_noise() in src/overlay/flat_art.cpp.
  function noise(slot, item, channel) {
    let h = Math.imul(slot, 0x9E3779B1) ^ Math.imul(item + 1, 0x85EBCA77) ^ Math.imul(channel + 1, 0xC2B2AE3D);
    h = Math.imul(h ^ (h >>> 15), 0x85EBCA6B);
    h = Math.imul(h ^ (h >>> 13), 0xC2B2AE35);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  const tone = (i) => TONES[i % TONES.length];
  // The same paint with its opacity multiplied by a.
  const fade = (c, a) => Array.isArray(c)
    ? [fade(c[0], a), fade(c[1], a)]
    : ((c & 0x00ffffff) | (Math.floor((c >>> 24) * clamp(a, 0, 1) + 0.5) << 24)) >>> 0;
  // Overshoots a little, then settles at 1.
  const pop = (t) => (t <= 0 ? 0 : 1 - Math.exp(-7 * t) * Math.cos(12 * t));
  const easeOut = (u) => 1 - Math.pow(1 - clamp(u, 0, 1), 3);
  // Distance covered after t seconds when drag k slows a start speed of v.
  const drag = (v, k, t) => (v * (1 - Math.exp(-k * t))) / k;
  // Opacity of something that appears and disappears during its life u = 0..1.
  const inOut = (u, start, end) => clamp(Math.min(u / start, (1 - u) / end), 0, 1);

  class Painter {
    constructor(seed, width) {
      this.seed = seed;
      this.w = width;
      this.groups = 0;
      this.out = []; // shapes: { top, bottom, points: [x, y, x, y, ...], group, opacity }
      this.end();
      this.at(0, 0);
    }
    rnd(item, channel, lo = 0, hi = 1) { return lo + (hi - lo) * noise(this.seed, item, channel); }
    // Everything drawn next is relative to (x, y), scaled and then turned.
    at(x, y, sx = 1, sy = 1, angle = 0) {
      this.x = x;
      this.y = y;
      this.sx = sx;
      this.sy = sy;
      this.c = Math.cos(angle);
      this.s = Math.sin(angle);
    }
    poly(o, paint, x = 0, y = 0, kx = 1, ky = 1) {
      const points = [];
      for (let i = 0; i < o.length; i += 2) {
        const px = (x + o[i] * kx) * this.sx, py = (y + o[i + 1] * ky) * this.sy;
        points.push(this.x + px * this.c - py * this.s, this.y + px * this.s + py * this.c);
      }
      const [top, bottom] = Array.isArray(paint) ? paint : [paint, paint];
      this.out.push({ top, bottom, points, group: this.group, opacity: this.opacity });
    }
    // Shapes between begin() and end() are drawn as one solid picture with this opacity. Without it,
    // overlapping parts would show through each other during a fade.
    begin(opacity) {
      this.group = ++this.groups;
      this.opacity = opacity;
    }
    end() {
      this.group = 0;
      this.opacity = 1;
    }
    sprite(id, paint, x = 0, y = 0, kx = 1, ky = 1) { this.poly(art.outlines[id], paint, x, y, kx, ky); }
    dot(x, y, rx, ry, paint) { this.sprite(DOT, paint, x, y, rx / 50, ry / 50); }
    // Line with round ends; the two ends can have different widths.
    bar(x0, y0, x1, y1, thick0, thick1, paint) {
      const from = Math.atan2(y1 - y0, x1 - x0) + Math.PI / 2, o = [];
      for (let i = 0; i < 16; i++) {
        const a = from + (Math.PI * (i % 8)) / 7 + (i < 8 ? 0 : Math.PI), r = (i < 8 ? thick0 : thick1) / 2;
        o.push((i < 8 ? x0 : x1) + Math.cos(a) * r, (i < 8 ? y0 : y1) + Math.sin(a) * r);
      }
      this.poly(o, paint);
    }
    ring(x, y, rx, ry, thick, paint) {
      const o = [];
      for (let i = 0; i <= 193; i++) {
        const outer = i <= 96, a = (TAU * (outer ? i : 193 - i)) / 96, k = outer ? 1 : Math.max(0, 1 - thick / rx);
        o.push(x + Math.cos(a) * rx * k, y + Math.sin(a) * ry * k);
      }
      this.poly(o, paint);
    }
    sparkle(x, y, r, paint) { // four-pointed star
      const o = [];
      for (let i = 0; i < 24; i++) {
        const c = Math.cos((TAU * i) / 24), s = Math.sin((TAU * i) / 24);
        o.push(x + r * c * c * c, y + r * s * s * s);
      }
      this.poly(o, paint);
    }
    glow(x, y, r, color, strength) { // stacked soft discs
      for (let i = 0; i < 5; i++) this.dot(x, y, r * (1 - i * 0.18), r * (1 - i * 0.18), fade(color, strength));
    }
    backdrop(paint) {
      this.at(0, 0);
      this.poly([-1, -1, this.w + 1, -1, this.w + 1, 101, -1, 101], paint);
    }
  }

  // A small, plain emoji: it pops in, nods and leaves.
  function drawThumb(p, t, down, ax, ay) {
    const skin = 0xffffc31a, line = 0xffe59a0c;
    const cx = clamp(ax * p.w, 13, Math.max(13, p.w - 13)), cy = clamp(ay * 100, 13, 87);
    const size = 0.24 * pop(t), nod = (0.22 * Math.exp(-1.2 * t) + 0.05) * Math.sin(t * 7), flip = down ? -1 : 1;
    // The same drawing is upside down for thumbs down.
    p.begin(1);
    p.at(cx, cy + 0.5 * Math.sin(t * 2.2), size, size * flip, flip * nod);
    p.sprite(BODY, down ? 0xffee4b5e : 0xff3d8bf2, -26, 11, 0.17, 0.42);
    p.bar(-3, 6, 5.5, -27, 19, 13.5, skin);
    p.sprite(BODY, skin, 4, 11, 0.44, 0.42);
    for (let i = 0; i < 4; i++) {
      const y = -4.8 + i * 10.5, end = 26 - (i === 0 ? 1 : i === 3 ? 4 : 0);
      p.bar(9, y, end, y, 10.6, 10.6, skin);
      if (i < 3) p.bar(13, y + 5.25, i === 2 ? 21 : 24.5, y + 5.25, 1.9, 1.9, line);
    }
    p.end();
  }

  let halfHeart = null;
  function foldedHeart(p, c, opacity) {
    if (!halfHeart) {
      const o = art.outlines[HEART];
      halfHeart = o.filter((v, i) => o[i - (i % 2)] >= 0);
    }
    p.begin(opacity);
    p.sprite(HEART, c);
    p.poly(halfHeart, fade(c[1], 0.38));
    p.bar(-33, -12, -25, -26, 7, 7, fade(WHITE, 0.6));
    p.dot(-16.5, -31.5, 3.4, 3.4, fade(WHITE, 0.6));
    p.end();
  }

  function drawHearts(p, t) {
    for (let i = 0; i < 66; i++) {
      const depth = i < 26 ? 0 : i < 52 ? 1 : 2; // far, middle, near
      const age = t - p.rnd(i, 1, -0.25, 2.2), u = age / (p.rnd(i, 2, 2.1, 2.6) - 0.25 * depth);
      if (u < 0 || u > 1) continue;
      const size = (depth === 0 ? 3.5 : depth === 1 ? 7.5 : 14) * p.rnd(i, 5, 0.8, 1.4);
      const phase = p.rnd(i, 4, 0, TAU), sway = (a) => p.rnd(i, 3) * p.w + Math.sin(a * 2.2 + phase) * (2 + 1.5 * depth), x = sway(age);
      const y = 110 - (108 + size) * (0.35 * u + 0.65 * easeOut(u)), alpha = inOut(u, 0.05, 0.25) * (depth === 0 ? 0.55 : 1);
      const beat = (size / 100) * (1 + 0.08 * Math.pow(Math.abs(Math.sin(age * 4.5)), 6)) * (0.6 + 0.4 * alpha);
      const angle = 0.28 * Math.sin(age * 1.8 + phase + 1.2), c = HEART_TONES[i % HEART_TONES.length];
      if (depth === 0) {
        p.at(x, y, beat, beat, angle);
        p.sprite(HEART, fade(c, alpha));
        continue;
      }
      for (let k = 1; k <= 3; k++) { // little dots left behind
        const r = size * (0.075 - 0.015 * k);
        p.at(sway(age - k * 0.11), y + size * (0.35 + 0.3 * k));
        p.dot(0, 0, r, r, fade(c[0], alpha * (0.8 - 0.2 * k)));
      }
      p.at(x + size * 0.04, y + size * 0.1, beat, beat, angle);
      p.sprite(HEART, fade(0xff2a0a2e, 0.2 * alpha));
      p.at(x, y, beat, beat, angle);
      foldedHeart(p, c, alpha);
    }
    for (let i = 0; i < 34; i++) {
      const life = p.rnd(i + 200, 3, 0.7, 1.3), age = t - 0.3 + p.rnd(i + 200, 0) * life;
      const round = Math.trunc(age / life), u = age / life - round, r = p.rnd(i + 200, 4, 0.7, 2.2) * Math.sin(Math.PI * u);
      p.at(p.rnd(i + 200 + round * 100, 1) * p.w, 100 * p.rnd(i + 200 + round * 100, 2) - 6 * u);
      if (t > 0.3) p.sparkle(0, 0, r, i % 3 ? WHITE : 0xffffc2dc);
    }
  }

  const CRESCENT = []; // shade along a balloon's right edge
  for (let i = 0; i <= 20; i++) CRESCENT.push(0.5 * Math.sin((Math.PI * i) / 20), -0.58 * Math.cos((Math.PI * i) / 20));
  for (let i = 19; i > 0; i--) CRESCENT.push(0.2 * Math.sin((Math.PI * i) / 20), -0.58 * Math.cos((Math.PI * i) / 20));

  function drawBalloons(p, t) {
    for (let i = 0; i < 27; i++) {
      const depth = Math.floor(i / 9);
      const age = t - p.rnd(i, 0, -0.35, 1.7), u = age / (p.rnd(i, 1, 3.1, 3.6) - 0.25 * depth);
      if (u < 0 || u > 1) continue;
      const size = (depth === 0 ? 6 : depth === 1 ? 10 : 16) * p.rnd(i, 5, 0.88, 1.15), phase = p.rnd(i, 3, 0, TAU);
      const x = ((((i * 5) % 9) + 0.5 + p.rnd(i, 2, -0.45, 0.45)) / 9) * p.w + Math.sin(age * 1.5 + phase) * (1.5 + depth);
      const y = 112 - (124 + size * 2.4) * u, angle = 0.13 * Math.cos(age * 1.5 + phase), alpha = depth === 0 ? 0.6 : 1;
      const c = tone(i), sway = (k) => Math.sin(k * 0.55 - age * 4 + phase) * 0.012 * size * k;
      p.begin(alpha);
      p.at(x, y, 1, 1, angle);
      for (let k = 0; k < 10; k++) {
        const top = size * 0.68, step = size * 0.13, thick = 0.02 * size + 0.1;
        p.bar(sway(k), top + k * step, sway(k + 1), top + (k + 1) * step, thick, thick, fade(WHITE, 0.85 - 0.075 * k));
      }
      p.poly([-0.025, 0.55, 0.025, 0.55, 0.085, 0.69, 0, 0.665, -0.085, 0.69], c[1], 0, 0, size, size);
      p.dot(0, 0, size * 0.5, size * 0.58, c);
      if (depth === 0) {
        p.end();
        continue;
      }
      p.poly(CRESCENT, fade(c[1], 0.55), 0, 0, size, size);
      p.at(x, y, size / 100, size / 100, angle + 0.55);
      p.dot(-23, -30, 7, 14, [0xb0ffffff, 0x30ffffff]);
      p.dot(-26, -8, 3.2, 4.4, 0x70ffffff);
      p.end();
    }
  }

  function drawConfetti(p, t) {
    for (let side = 0; side < 2; side++) { // muzzle flash
      const u = t / 0.45, r = 46 * easeOut(u) + 1;
      if (u >= 1) break;
      p.at(side ? p.w : 0, 100);
      p.glow(0, 0, 34 * easeOut(u), GOLD[0], 0.16 * (1 - u));
      p.ring(0, 0, r, r, 2.5 * (1 - u) + 0.1, fade(WHITE, 0.8 * (1 - u)));
    }
    for (let i = 0; i < 270; i++) {
      const gun = i % 5; // two from each corner, one from the top
      const near = i < 110 ? 0.65 : i < 220 ? 1 : 1.7; // depth
      const age = t - p.rnd(i, 0, 0, gun === 4 ? 1.7 : 0.4);
      if (age < 0) continue;
      const k = 1.6, fall = 25 + 11 * near, phase = p.rnd(i, 4, 0, TAU);
      let x, y;
      if (gun === 4) {
        x = p.rnd(i, 1) * p.w;
        y = -6 + fall * 0.9 * age;
      } else {
        x = (gun % 2 ? 0 : p.w) + (gun % 2 ? 1 : -1) * drag(p.rnd(i, 1, 0.05, 0.85) * p.w * k, k, age);
        y = 102 - drag(p.rnd(i, 2, 0.55, 1.35) * 100 * k + fall, k, age) + fall * age;
      }
      x += Math.sin(age * 2.6 + phase) * 2.6 * Math.min(1, age); // flutter
      if (y > 110) continue;
      const turn = Math.cos(age * p.rnd(i, 3, 4, 10) + phase), angle = phase + age * (i % 2 ? 1.6 : -1.6);
      const c = tone(Math.floor(i / 5) + i), alpha = near < 0.8 ? 0.75 : 1;
      const open = Math.max(0.12, Math.abs(turn)), paint = fade(turn > 0 ? c : c[1], alpha); // front or back
      p.at(x, y, near, near * open, angle);
      switch (i % 9) {
        case 0: case 1: p.dot(0, 0, 0.95, 0.95, paint); break;
        case 2: p.poly([0, -1.3, 1.25, 0.9, -1.25, 0.9], paint); break;
        case 3:
          p.at(x, y, near, near, angle);
          p.ring(0, 0, 1.2, 1.2 * open, 0.45, paint);
          break;
        case 4: { // curling ribbon
          p.at(x, y, near, near, angle * 0.4);
          const r = [], curl = (n, dx) => r.push(Math.sin(n * 0.75 - age * 7 + phase) * 1.1 + dx, (n - 8) * 0.55);
          for (let n = 0; n <= 16; n++) curl(n, -0.4);
          for (let n = 16; n >= 0; n--) curl(n, 0.4);
          p.poly(r, fade(c, alpha));
          break;
        }
        case 5:
          p.at(x, y, near, near, angle * 0.5);
          p.sparkle(0, 0, 1.8 * open, fade(WHITE, alpha));
          break;
        default: p.sprite(BODY, paint, 0, 0, i % 2 ? 0.032 : 0.017, i % 2 ? 0.018 : 0.026);
      }
    }
  }

  function drawFireworks(p, t) {
    p.backdrop([0x8c0b1030, 0x400b1030]);
    for (let i = 0; i < 9; i++) {
      const id = i * 100, kind = i % 3; // peony, double ring, willow
      const age = t - i * 0.33, fuse = 0.6;
      if (age < 0) continue;
      const tx = ((((i * 4) % 9) + 0.5 + p.rnd(id, 0, -0.4, 0.4)) / 9) * p.w, ty = p.rnd(id, 1, 18, 46);
      const main = kind === 2 ? GOLD : tone(i + 2), other = kind === 2 ? GOLD : tone(i + 4);
      if (age < fuse) { // rising comet
        const rise = (a) => 102 + (ty - 102) * easeOut(a / fuse);
        const y = rise(age), tail = rise(Math.max(0, age - 0.13)), wobble = 0.5 * Math.sin(age * 22);
        p.at(0, 0);
        p.bar(tx, tail + 2, tx + wobble, y, 0.1, 1.5, [WHITE, fade(main[0], 0)]);
        p.glow(tx + wobble, y, 2.6, main[0], 0.22);
        continue;
      }
      const boom = age - fuse, u = boom / (kind === 2 ? 1.9 : 1.45);
      if (u >= 1) continue;
      p.at(tx, ty);
      if (boom < 0.35) p.glow(0, 0, 26 * easeOut(boom / 0.2), main[0], 0.3 * (1 - boom / 0.35));
      if (u < 0.6) {
        const r = 30 * easeOut(u / 0.6) + 0.5;
        p.ring(0, 0, r, r, 0.8 * (1 - u / 0.6) + 0.05, fade(WHITE, 0.4 * (1 - u / 0.6)));
      }
      const count = kind === 2 ? 44 : 72;
      for (let j = 0; j < count; j++) {
        const item = id + 10 + j, inner = kind === 1 ? j >= 40 : j % 2 === 1;
        let a = (TAU * j) / count, v;
        if (kind === 1) {
          a = inner ? (TAU * j) / 32 : (TAU * j) / 40;
          v = inner ? 62 : 112;
        } else {
          a += p.rnd(item, 0, -0.08, 0.08);
          v = (kind === 2 ? 78 : 118) * Math.sqrt(p.rnd(item, 1, 0.12, 1));
        }
        const k = kind === 2 ? 2.3 : 3.4, g = kind === 2 ? 15 : 6, trail = kind === 2 ? 0.36 : 0.17;
        const px = (b) => Math.cos(a) * drag(v, k, b), py = (b) => Math.sin(a) * drag(v, k, b) + g * b * b;
        const before = Math.max(0, boom - trail * (1 + boom)), hx = px(boom), hy = py(boom);
        const alpha = Math.pow(1 - u, 0.5), thick = (inner ? 1.15 : 1.6) * (1 - 0.55 * u), c = inner ? other : main;
        p.bar(px(before), py(before), hx, hy, 0.05, thick, fade(boom < 0.1 ? WHITE : c[0], alpha));
        if (u > 0.4 && p.rnd(item + Math.floor(t * 14) * 37, 5) < 0.25) p.sparkle(hx, hy, 1.9 * (1.2 - u), WHITE);
        else if (j % 3 === 0) p.dot(hx, hy, thick * 0.42, thick * 0.42, fade(WHITE, alpha));
      }
    }
  }

  function drawMeteors(p, t) {
    const start = easeOut(t / 0.6);
    p.backdrop([fade(0xd0100c36, start), fade(0x603a1a5e, start)]);
    for (let i = 0; i < 80; i++) { // twinkling stars
      const r = p.rnd(i, 2, 0.15, 0.5) * start * (0.65 + 0.35 * Math.sin(t * p.rnd(i, 3, 2, 6) + i));
      p.at(p.rnd(i, 0) * p.w, 100 * Math.pow(p.rnd(i, 1), 1.4));
      if (i % 6) p.dot(0, 0, r, r, fade(WHITE, 0.8));
      else p.sparkle(0, 0, r * 3.6, i % 12 ? WHITE : 0xffc9b8ff);
    }
    const slant = 0.62, dx = -Math.cos(slant), dy = Math.sin(slant); // flying down and to the left
    for (let i = 0; i < 40; i++) {
      const depth = i < 20 ? 0 : i < 34 ? 1 : 2; // far, middle, near
      const age = t - (depth === 2 ? 0.45 + (i - 34) * 0.58 : p.rnd(i + 100, 0, 0.1, 3.7)), u = age / (1.5 - 0.25 * depth);
      if (u <= 0 || u >= 1) continue;
      const size = (depth === 0 ? 0.55 : depth === 1 ? 1.2 : 2.7) * p.rnd(i + 100, 2, 0.85, 1.2);
      const tail = (depth === 0 ? 20 : depth === 1 ? 38 : 62) * Math.min(1, u * 3);
      const sx = p.rnd(i + 100, 1, 0.25, 1) * p.w + 85, sy = depth === 2 ? -48 + 9 * ((i * 2) % 5) : p.rnd(i + 100, 3, -55, 0);
      const far = u * 255, x = sx + dx * far, y = sy + dy * far, alpha = (depth === 0 ? 0.6 : 1) * inOut(u, 0.05, 0.2);
      const c = tone(i * 5 + depth);
      const trail = (length, thick, color) => p.bar(x - dx * length, y - dy * length, x, y, 0.05, thick, [fade(color, 0), color]);
      p.at(0, 0);
      if (depth > 0) {
        p.glow(x, y, size * 3.6, c[0], 0.13 * alpha);
        trail(tail, size * 3, fade(c[1], 0.3 * alpha));
      }
      trail(tail * 0.85, size * 1.7, fade(c[0], 0.9 * alpha));
      trail(tail * 0.4, size * 0.9, fade(WHITE, alpha));
      p.dot(x, y, size * 0.62, size * 0.62, fade(WHITE, alpha));
      for (let k = 0; k < depth * 9; k++) { // sparks shed along the way
        const id = 2000 + i * 40 + k, back = (age * 1.6 + p.rnd(id, 0)) % 1, side = (p.rnd(id, 1) - 0.5) * size * 5 * back;
        const at = 3 + back * tail * 0.75, left = 1 - back;
        const px = x - dx * at + dy * side, py = y - dy * at - dx * side + 5 * back * back;
        if (k % 3) p.dot(px, py, size * 0.2 * left, size * 0.2 * left, fade(k % 2 ? WHITE : c[0], alpha));
        else p.sparkle(px, py, size * 0.75 * left, fade(GOLD[0], alpha));
      }
    }
  }

  // Small music icons, about ten units tall around (0, 0). c is the main tone.
  function musicNote(p, pair, head, stem) {
    p.dot(-1.6, 3, 1.75, 1.35, head);
    p.bar(-0.2, 3, -0.2, -3.4, 0.62, 0.62, stem);
    if (pair) {
      p.dot(3.4, 2.2, 1.75, 1.35, head);
      p.bar(4.8, 2.2, 4.8, -4.2, 0.62, 0.62, stem);
      p.poly([-0.5, -3.9, 5.1, -4.8, 5.1, -2.9, -0.5, -2], stem);
    } else {
      p.poly([-0.5, -3.9, 0.6, -2.6, 2.5, -1.5, 2.6, 0.6, 1.7, -0.4, -0.5, -1.4], stem);
    }
  }

  function guitar(p, c) {
    const wood = 0xffa0664a;
    p.bar(0, 0, 0, -6, 0.95, 0.8, wood);
    p.poly([-0.75, -5.6, 0.75, -5.6, 1, -7.8, -1, -7.8], wood);
    for (let i = 0; i < 2; i++) { // tuning pegs
      p.dot(-1.15, -6.3 - i * 0.9, 0.32, 0.26, GOLD[0]);
      p.dot(1.15, -6.3 - i * 0.9, 0.32, 0.26, GOLD[0]);
    }
    p.dot(0, 0.7, 2.05, 1.9, c[0]);
    p.dot(0, 3.7, 2.85, 2.55, c);
    p.dot(0, 1.7, 0.95, 0.95, 0xff3a2038);
    p.bar(-1, 4.5, 1, 4.5, 0.6, 0.6, wood);
    p.bar(0, 4.5, 0, -6, 0.16, 0.16, fade(WHITE, 0.8));
    p.bar(-1.9, 3.2, -1.6, 2.5, 0.45, 0.45, fade(WHITE, 0.6));
  }

  function microphone(p, c) {
    p.bar(0, 0, 0, 6, 2.7, 1.5, c);
    p.bar(-0.55, 1.2, -0.4, 4.6, 0.4, 0.3, fade(WHITE, 0.5));
    p.dot(0, -2.6, 2.4, 2.4, [0xfff4f6fb, 0xffb9c1d6]);
    for (let i = -1; i <= 1; i++) { // mesh
      const top = -4.1 + Math.abs(i) * 0.5, bottom = -1.5 - Math.abs(i) * 0.2;
      p.bar(i * 1.1 - 0.5, top, i * 1.1 + 0.5, bottom, 0.22, 0.22, 0xff8b94b0);
      p.bar(i * 1.1 + 0.5, top, i * 1.1 - 0.5, bottom, 0.22, 0.22, 0xff8b94b0);
    }
    p.bar(-1.7, -0.6, 1.7, -0.6, 0.95, 0.95, c[1]);
  }

  function soundWave(p, c, t) {
    [1.4, 2.9, 4.2, 2.6, 1.5].forEach((height, i) => {
      const h = height * (0.7 + 0.35 * Math.sin(t * 11 + i * 1.7));
      p.bar((i - 2) * 1.75, -h, (i - 2) * 1.75, h, 1, 1, c);
    });
  }

  // Small and at the sides, so that the person in the middle remains visible.
  function drawMusic(p, t) {
    const start = easeOut(t / 0.6) * clamp((4.2 - t) / 0.5, 0, 1);
    for (let n = 0; n < 3; n++) { // thin waves along the bottom edge
      const upper = [], lower = [], beat = 0.75 + 0.25 * Math.sin(t * 6 + n);
      for (let k = 0; k <= 90; k++) {
        const u = k / 90, swell = Math.sin(Math.PI * u * 3 + n + t);
        const y = 95.5 + n * 0.8 + 2.3 * start * beat * Math.sin(u * TAU * (2.5 + 0.5 * n) - t * (3.2 - 0.7 * n) + n * 2) * (0.35 + 0.65 * swell * swell);
        upper.push(u * p.w, y - 0.3);
        lower.unshift(u * p.w, y + 0.3);
      }
      p.at(0, 0);
      p.poly(upper.concat(lower), fade(tone(n * 2 + 1)[0], 0.9 * start));
    }

    for (let i = 0; i < 44; i++) {
      const depth = i < 14 ? 0 : i < 32 ? 1 : 2; // far, middle, near
      const order = (i * 17) % 44; // launch order, alternating between the sides
      const age = t - 0.05 - (2.3 * (order + p.rnd(i, 0))) / 44, u = age / p.rnd(i, 1, 1.6, 2.1);
      if (u <= 0 || u >= 1) continue;
      const spot = ((((i * 7) % 11) + p.rnd(i, 2)) / 11) * 0.33 + 0.01; // the middle third stays empty
      const x = ((order + Math.floor(order / 4)) % 2 ? 1 - spot : spot) * p.w + Math.sin(age * 2.4 + i) * 1.6;
      const y = 97 - (72 + 22 * p.rnd(i, 3)) * (0.5 * u + 0.5 * easeOut(u));
      const size = (depth === 0 ? 0.45 : depth === 1 ? 0.72 : 0.98) * pop(age) * (1 + 0.06 * Math.sin(t * 12.5));
      const alpha = inOut(u, 0.06, 0.3) * (depth === 0 ? 0.6 : 1), swing = 0.2 * Math.sin(age * 2.8 + i * 2);
      const c = tone(i * 5 + Math.floor(i / 6)), kind = i % 4;
      p.begin(alpha);
      p.at(x, y, size, size, swing + (kind === 1 ? 0.55 : kind === 2 ? (i % 8 === 2 ? 0.5 : -0.5) : 0));
      if (kind === 0) musicNote(p, i % 8 !== 0, c, c[1]);
      else if (kind === 1) guitar(p, c);
      else if (kind === 2) microphone(p, c);
      else soundWave(p, c, t + i);
      p.end();
    }
  }

  const EFFECTS = {
    thumbs_up: [3.0, (p, t, ax, ay) => drawThumb(p, t, false, ax, ay)],
    thumbs_down: [3.0, (p, t, ax, ay) => drawThumb(p, t, true, ax, ay)],
    fireworks: [4.8, drawFireworks],
    rain: [4.6, drawMeteors],
    balloons: [5.2, drawBalloons],
    confetti: [4.6, drawConfetti],
    hearts: [4.7, drawHearts],
    lasers: [4.2, drawMusic]
  };

  function reactionShapes(kind, t, seed, width, ax, ay) {
    const [duration, paint] = EFFECTS[kind];
    const left = duration - t;
    if (t < 0 || left <= 0) return [];
    const p = new Painter(seed, width);
    paint(p, t, ax, ay);
    if (left < FADE) {
      for (const s of p.out) {
        if (s.group) {
          s.opacity *= left / FADE;
          continue;
        }
        s.top = fade(s.top, left / FADE);
        s.bottom = fade(s.bottom, left / FADE);
      }
    }
    return p.out;
  }

  const css = (c) => `rgba(${(c >>> 16) & 255},${(c >>> 8) & 255},${c & 255},${(c >>> 24) / 255})`;
  function fillShape(c, { top, bottom, points }) {
    let lo = Infinity, hi = -Infinity;
    c.beginPath();
    for (let i = 0; i < points.length; i += 2) {
      c.lineTo(points[i], points[i + 1]);
      lo = Math.min(lo, points[i + 1]);
      hi = Math.max(hi, points[i + 1]);
    }
    if (top === bottom || hi <= lo) {
      c.fillStyle = css(top);
    } else {
      const gradient = c.createLinearGradient(0, lo, 0, hi);
      gradient.addColorStop(0, css(top));
      gradient.addColorStop(1, css(bottom));
      c.fillStyle = gradient;
    }
    c.fill();
  }

  const layer = document.createElement("canvas").getContext("2d");
  function fillShapes(c, shapes, scale) {
    const { width, height } = c.canvas;
    for (let i = 0; i < shapes.length;) {
      const { group, opacity } = shapes[i];
      let end = i + 1;
      while (group && end < shapes.length && shapes[end].group === group) end++;
      const parts = shapes.slice(i, end);
      i = end;
      if (opacity >= 1) {
        for (const s of parts) fillShape(c, s);
        continue;
      }
      // Draw the group solid on its own layer, then copy that with the group's opacity.
      let x0 = width, y0 = height, x1 = 0, y1 = 0;
      for (const { points } of parts) {
        for (let k = 0; k < points.length; k += 2) {
          x0 = Math.min(x0, points[k] * scale);
          x1 = Math.max(x1, points[k] * scale);
          y0 = Math.min(y0, points[k + 1] * scale);
          y1 = Math.max(y1, points[k + 1] * scale);
        }
      }
      x0 = Math.max(0, Math.floor(x0) - 1);
      y0 = Math.max(0, Math.floor(y0) - 1);
      const w = Math.min(width, Math.ceil(x1) + 1) - x0, h = Math.min(height, Math.ceil(y1) + 1) - y0;
      if (w <= 0 || h <= 0 || opacity <= 0) continue;
      if (layer.canvas.width !== width || layer.canvas.height !== height) {
        layer.canvas.width = width;
        layer.canvas.height = height;
      }
      layer.setTransform(1, 0, 0, 1, 0, 0);
      layer.clearRect(x0, y0, w, h);
      layer.setTransform(scale, 0, 0, scale, 0, 0);
      for (const s of parts) fillShape(layer, s);
      c.save();
      c.setTransform(1, 0, 0, 1, 0, 0);
      c.globalAlpha = opacity;
      c.drawImage(layer.canvas, x0, y0, w, h, x0, y0, w, h);
      c.restore();
    }
  }
  // --- end flat reactions ---

  const MAX_ACTIVE_EFFECTS = 3;
  const effects = [];
  let artLoading = false;
  let rafId = null;
  let destroyed = false;

  function loadArt() {
    if (art || artLoading || destroyed) return;
    artLoading = true;
    fetch("/emoji/art.json", { cache: "no-cache" })
      .then((resp) => (resp.ok ? resp.json() : null))
      .then((data) => {
        if (!data || !data.outlines) return;
        art = data;
        startLoop();
      })
      .catch(() => {}) // tried again on the next connection or reaction
      .finally(() => { artLoading = false; });
  }

  function triggerEffect(kind, anchor) {
    if (!Object.hasOwn(EFFECTS, kind)) return;
    const ok = anchor && Number.isFinite(anchor.x) && Number.isFinite(anchor.y);
    const ax = ok ? clamp(anchor.x, 0, 1) : 0.5;
    if (effects.length >= MAX_ACTIVE_EFFECTS) effects.shift();
    effects.push({
      kind,
      start: performance.now(),
      seed: Math.floor(Math.random() * 0x7fffffff),
      ax: mirrorMode ? 1 - ax : ax,
      ay: ok ? clamp(anchor.y, 0, 1) : 0.5
    });
    loadArt();
    startLoop();
  }

  function clearCanvas() {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function draw(now) {
    rafId = null;
    for (let i = effects.length - 1; i >= 0; i--) {
      if ((now - effects[i].start) * 0.001 >= EFFECTS[effects[i].kind][0]) effects.splice(i, 1);
    }
    clearCanvas();
    const scale = canvas.height / 100;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    for (const fx of effects) {
      const t = Math.max(0, now - fx.start) * 0.001;
      fillShapes(ctx, reactionShapes(fx.kind, t, fx.seed, canvas.width / scale, fx.ax, fx.ay), scale);
    }
    startLoop();
  }

  function startLoop() {
    if (rafId !== null || destroyed || document.hidden || effects.length === 0 || !art) return;
    rafId = requestAnimationFrame(draw);
  }

  function stopLoop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function clearEffects() {
    effects.length = 0;
    clearCanvas();
  }

  loadArt();

  let lastTriggerId = -1;
  let es = null;
  let connGen = 0;
  let retryTimer = null;
  let retryDelayMs = 500;

  function applyState(st) {
    if (!st || typeof st !== "object") return;
    if (debugMode) {
      if (st.enabled === false) {
        debugTxt.textContent = "Reactions module disabled (--no-reactions).";
        holdBar.style.width = "0%";
      } else {
        const posesTxt = Array.isArray(st.poses) && st.poses.length ? ` [${st.poses.join(", ")}]` : "";
        debugTxt.textContent =
          `REACTIONS | hands=${st.hands ?? 0}${posesTxt} | candidate=${st.candidate || "none"} | last=${st.reaction || "none"}\n` +
          `keys 1-8 preview: 1👍 2👎 3🎈 4🎉 5🎆 6🌧️ 7❤️ 8🤘`;
        const progress = Number.isFinite(st.progress) ? clamp(st.progress, 0, 1) : 0;
        holdBar.style.width = `${Math.round(progress * 100)}%`;
      }
    }
    if (st.enabled === false) return;
    if (typeof st.trigger_id !== "number" || !Number.isFinite(st.trigger_id)) return;
    const tid = st.trigger_id;
    const anchor = framedMode && st.framed_anchor ? st.framed_anchor : st.anchor;
    if (lastTriggerId === -1 || tid < lastTriggerId) {
      lastTriggerId = tid;
      if (st.active && st.reaction && st.reaction !== "none") {
        triggerEffect(st.reaction, anchor);
      }
      return;
    }
    if (tid > lastTriggerId) {
      lastTriggerId = tid;
      if (st.active && st.reaction && st.reaction !== "none") {
        triggerEffect(st.reaction, anchor);
      }
    }
  }

  function disconnect() {
    connGen += 1;
    if (retryTimer !== null) { clearTimeout(retryTimer); retryTimer = null; }
    if (es) { es.close(); es = null; }
  }

  function connect() {
    if (destroyed || document.hidden) return;
    disconnect();
    const myGen = connGen;
    const src = new EventSource("/api/reactions/events");
    es = src;
    src.onopen = () => {
      if (myGen !== connGen || destroyed || es !== src) { src.close(); return; }
      retryDelayMs = 500;
      loadArt();
    };
    src.onmessage = (ev) => {
      if (myGen !== connGen || destroyed || es !== src) return;
      try { applyState(JSON.parse(ev.data)); } catch {}
    };
    src.onerror = () => {
      if (myGen !== connGen || destroyed || es !== src) return;
      src.close();
      es = null;
      if (retryTimer !== null) { clearTimeout(retryTimer); retryTimer = null; }
      const delay = retryDelayMs;
      retryDelayMs = Math.min(5000, retryDelayMs * 2);
      retryTimer = setTimeout(() => { retryTimer = null; connect(); }, delay);
    };
  }

  window.addEventListener("online", () => {
    if (destroyed || document.hidden) return;
    retryDelayMs = 500;
    if (!es) connect();
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stopLoop();
      clearEffects();
      disconnect();
    } else {
      retryDelayMs = 500;
      resize();
      connect();
      startLoop();
    }
  });

  window.addEventListener("pagehide", (ev) => {
    if (!ev || !ev.persisted) destroyed = true;
    stopLoop();
    if (ev && ev.persisted) {
      clearEffects();
    }
    disconnect();
  });
  window.addEventListener("pageshow", (ev) => {
    if (ev && ev.persisted && !destroyed && !document.hidden) {
      retryDelayMs = 500;
      resize();
      connect();
      startLoop();
    }
  });

  if (debugMode) {
    const PREVIEW = ["thumbs_up", "thumbs_down", "balloons", "confetti", "fireworks", "rain", "hearts", "lasers"];
    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key >= "1" && e.key <= "8") {
        triggerEffect(PREVIEW[Number(e.key) - 1], { x: 0.5, y: 0.5 });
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
