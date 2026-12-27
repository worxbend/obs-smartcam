// Playground: the fluid, flame and fireball masks, moved by the pointer.
function createMaskDemo() {
  const canvas = document.getElementById("mask-demo-canvas");
  const energyVal = document.getElementById("mask-energy-val");
  const energyBar = document.getElementById("mask-energy-bar");
  const paletteBtns = document.querySelectorAll("[data-mask-palette]");

  let style = "fireball";
  let view = "camera";
  let palette = "fire";
  let intensity = 1.1;
  let dpr = 1;
  let active = false;
  let reducedMotion = false;
  let energyPct = -1;

  // The engine of the app, with numbers of its own for this small canvas.
  const engine = createMaskEngine({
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
  const { phys } = engine;
  const pointer = { on: false, x: 0.5, y: 0.5, movedAt: 0 };
  const person = { x: 0.5, y: 0.5 }; // center of the face
  const loop = createDemoLoop(draw);

  // The ring view is drawn here first, because its inside is cut out. It takes memory only while used.
  const ringBuf = document.createElement("canvas");
  const ringCtx = ringBuf.getContext("2d");
  function sizeRingBuf() {
    const used = active && view === "ring";
    const width = used ? canvas.width : 0, height = used ? canvas.height : 0;
    if (ringBuf.width === width && ringBuf.height === height) return;
    ringBuf.width = width;
    ringBuf.height = height;
  }
  sizeRingBuf();

  function resize() {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return;
    const nextDpr = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.floor(Math.round(rect.width) * nextDpr), height = Math.floor(Math.round(rect.height) * nextDpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      engine.clearParticles();
    }
    if (dpr !== nextDpr) engine.clearParticles();
    dpr = nextDpr;
    sizeRingBuf();
  }

  function showEnergy(pct) {
    if (pct === energyPct) return;
    energyPct = pct;
    energyVal.textContent = `${pct}%`;
    energyBar.style.width = `${pct}%`;
  }

  function setMotion(vx, vy, energy) {
    phys.rawVx = vx;
    phys.rawVy = vy;
    phys.rawEnergy = energy;
  }

  function reset() {
    pointer.on = false;
    person.x = 0.5;
    person.y = 0.5;
    engine.reset();
    showEnergy(0);
  }

  function releasePointer() {
    pointer.on = false;
    setMotion(0, 0, 0);
    if (reducedMotion) {
      reset();
      loop.redraw();
    }
  }

  function onPointer(e) {
    const r = canvas.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const x = clamp((e.clientX - r.left) / r.width, 0, 1), y = clamp((e.clientY - r.top) / r.height, 0, 1);
    const now = performance.now();
    if (pointer.on) {
      const dt = Math.max(0.008, (now - pointer.movedAt) * 0.001);
      const vx = Math.tanh(((x - pointer.x) / dt) * 0.85), vy = Math.tanh(((y - pointer.y) / dt) * 0.85);
      setMotion(vx, vy, Math.min(1.15, Math.hypot(vx, vy) * 1.1));
    }
    Object.assign(pointer, { on: true, x, y, movedAt: now });
    person.x = 0.5 + (x - 0.5) * 0.16;
    person.y = 0.5 + (y - 0.5) * 0.14;
    loop.scheduleRedraw();
  }

  function updateInput(now, dt) {
    if (reducedMotion) {
      if (!pointer.on) setMotion(0, 0, 0);
    } else if (now - pointer.movedAt > 1200) {
      pointer.on = false;
    }
    if (pointer.on) {
      if (now - pointer.movedAt > 85) fadeMotion(phys, dt);
    } else if (!reducedMotion) {
      // A gentle figure eight until the visitor moves the pointer.
      const t = now * 0.0011;
      const vx = Math.cos(t) * 0.38, vy = Math.cos(t * 2) * 0.14;
      setMotion(vx, vy, Math.min(0.75, Math.hypot(vx, vy) * 1.15));
      person.x = 0.5 + Math.sin(t) * 0.05;
      person.y = 0.5 + Math.sin(t * 2) * 0.025;
    }
  }

  // Here the intensity slider also changes the waves of the liquid.
  function siteFluidRadius(theta, f) {
    const wave = engine.fluidRadius(theta, f) / f.r0 - 1;
    return f.r0 * Math.max(0.55, 1 + wave * f.intensity);
  }

  function drawMaskParticles(c, f) {
    if (!reducedMotion) engine.spawnParticles(f);
    engine.drawParticles(c, f);
  }

  function drawMaskView(c, f) {
    const calm = f.style === "fluid" && f.act <= 0.25; // no drops then
    if (!calm && !reducedMotion) engine.spawnParticles(f);
    engine.drawWhiteMask(c, f);
  }

  function drawRingView(c, f) {
    const { cx, cy, r0, act, pal, intensity } = f;
    const { width, height } = canvas;
    const fluid = f.style === "fluid";
    ringCtx.clearRect(0, 0, width, height);
    const bloom = ringCtx.createRadialGradient(cx, cy, r0 * 0.78, cx, cy, r0 * (1.45 + 0.25 * act));
    bloom.addColorStop(0, rgba(pal.inner, 0));
    bloom.addColorStop(0.35, rgba(pal.mid, (fluid ? 0.26 : 0.44) * intensity));
    bloom.addColorStop(0.75, rgba(pal.outer, 0.18 * intensity));
    bloom.addColorStop(1, rgba(pal.outer, 0));
    ringCtx.fillStyle = bloom;
    ringCtx.fillRect(0, 0, width, height);
    if (!fluid) engine.drawTongues(ringCtx, f);
    engine.drawHollowRim(ringCtx, f);
    drawMaskParticles(ringCtx, f);
    c.drawImage(ringBuf, 0, 0);
  }

  // A stylized presenter in the mask, with the burning or liquid rim around it.
  function drawCameraView(c, f) {
    const { cx, cy, r0, act, pal, intensity } = f;
    const { width, height } = canvas;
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
    if (!fluid) engine.drawTongues(c, f);

    c.save();
    traceContour(c, f.pts);
    c.clip();
    const room = c.createLinearGradient(0, 0, width, height);
    room.addColorStop(0, "#172554");
    room.addColorStop(1, "#0b1120");
    c.fillStyle = room;
    c.fillRect(0, 0, width, height);
    const lower = f.style === "flame" ? 16 * f.dpr : 0;
    drawStylizedPerson(c, person.x * width, person.y * height + lower, r0 * 0.92, false);
    c.restore();

    engine.drawPictureRim(c, f);
    drawMaskParticles(c, f);
  }

  function draw(now, dt) {
    updateInput(now, dt);
    const { width, height } = canvas;
    const f = engine.step(dt, {
      style, palette, intensity, wobble: 0.068, tempo: reducedMotion ? 0 : 1, dpr,
      cx: width * 0.5,
      cy: height * (style === "flame" ? 0.55 : 0.5),
      r0: Math.min(width, height) * (style === "fluid" ? 0.37 : 0.32)
    });
    f.pts = style === "fluid" ? engine.contour(f, siteFluidRadius) : engine.contour(f);

    const c = canvas.getContext("2d");
    c.clearRect(0, 0, width, height);
    if (view === "mask") drawMaskView(c, f);
    else if (view === "ring") drawRingView(c, f);
    else drawCameraView(c, f);
    showEnergy(Math.round(clamp(phys.energy, 0, 1) * 100));
  }

  // Lets one button of a group be chosen; key is the name of its data attribute.
  function onChoice(buttons, key, apply) {
    buttons.forEach((b) => b.addEventListener("click", () => {
      apply(b.dataset[key]);
      choose(buttons, b);
      loop.redraw();
    }));
  }
  onChoice(document.querySelectorAll("[data-mask-style]"), "maskStyle", (chosen) => {
    if (style !== chosen) engine.clearParticles();
    style = chosen;
  });
  onChoice(document.querySelectorAll("[data-mask-view]"), "maskView", (chosen) => {
    if (view !== chosen) engine.clearParticles();
    view = chosen;
    paletteBtns.forEach((b) => { b.disabled = view === "mask"; });
    sizeRingBuf();
  });
  onChoice(paletteBtns, "maskPalette", (chosen) => { palette = chosen; });
  document.getElementById("mask-intensity").addEventListener("input", (e) => {
    intensity = Number(e.target.value);
    loop.redraw();
  });

  canvas.addEventListener("pointermove", onPointer);
  canvas.addEventListener("pointerdown", onPointer);
  canvas.addEventListener("pointerleave", releasePointer);
  canvas.addEventListener("pointercancel", releasePointer);
  canvas.addEventListener("pointerup", (e) => {
    if (e.pointerType !== "mouse") releasePointer();
  });

  function onResize() {
    if (!active) return;
    resize();
    loop.redraw();
  }
  window.addEventListener("resize", onResize);
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(onResize).observe(canvas);

  return {
    releasePointer,
    setActive(on, reduced) {
      if (!on || reduced !== reducedMotion) reset();
      active = on;
      reducedMotion = reduced;
      if (active) resize();
      sizeRingBuf();
      loop.setActive(active, reducedMotion);
    }
  };
}
