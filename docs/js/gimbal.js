// Playground: a simulation of the auto-framing, with the pointer as the person's face.
function createGimbalDemo() {
  const MANUAL_HOLD_MS = 2200; // the face stays where a touch or "Recenter" put it
  const SENSOR_ASPECT = 16 / 9;
  const SENSOR_WIDTH = 1280, SENSOR_HEIGHT = 720; // for the numbers below the pictures
  const FACE_HEIGHT = 0.34; // of the output, at any distance ...
  const MAX_ZOOM = 2.4; // ... as far as the zoom allows
  const FACE_LINE = 0.42; // height of the face in the output, from the top
  const DEAD_ZONE = 0.045; // the crop ignores movement smaller than this part of its width
  const SETTLED = 0.008; // close enough after "Recenter"
  const PAN_SECONDS = 0.45, ZOOM_SECONDS = PAN_SECONDS * 2.2;

  const sensorCanvas = document.getElementById("gimbal-sensor");
  const outputCanvas = document.getElementById("gimbal-output");
  const sizeSlider = document.getElementById("gimbal-size");
  const shapeBtns = document.querySelectorAll("[data-gimbal-shape]");
  const zoomStat = document.getElementById("gimbal-stat-zoom");
  const cropStat = document.getElementById("gimbal-stat-crop");
  const anchorStat = document.getElementById("gimbal-stat-anchor");

  let shape = "rect";
  let phase = 0; // time of the moving shapes
  const loop = createDemoLoop(draw);

  // Positions and sizes are parts of the sensor picture, 0..1.
  const face = { x: 0.52, y: 0.45, h: 0.24 };
  const pointer = { inside: false, holdUntil: 0 };
  let swayStart = null; // when the face began to sway by itself
  const camera = { x: 0.5, y: 0.46, zoom: 1.45, vx: 0, vy: 0, vz: 0, recentering: false };

  function releasePointer() {
    pointer.inside = false;
    pointer.holdUntil = 0;
    swayStart = null;
  }

  function holdFace() {
    pointer.inside = false;
    pointer.holdUntil = performance.now() + MANUAL_HOLD_MS;
    swayStart = null;
  }

  function onPointer(e) {
    const r = sensorCanvas.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    face.x = clamp((e.clientX - r.left) / r.width, 0.14, 0.86);
    face.y = clamp((e.clientY - r.top) / r.height, 0.18, 0.82);
    pointer.inside = true;
    pointer.holdUntil = 0;
    swayStart = null;
    loop.scheduleRedraw();
  }

  function onPointerGone() {
    pointer.inside = false;
  }

  // The face moves gently while nobody steers it.
  function updateSway(now) {
    if (pointer.inside || now < pointer.holdUntil) return;
    if (swayStart === null) swayStart = now;
    const t = (now - swayStart) * 0.00075;
    face.x = 0.5 + Math.sin(t) * 0.22;
    face.y = 0.46 + Math.sin(t * 1.7) * 0.08;
  }

  // A critically damped spring, as in the app; returns the new position and speed.
  function stepSpring(x, v, target, seconds, dt) {
    const omega = 2 / seconds;
    const e = x - target;
    const decay = Math.exp(-omega * dt);
    return [target + (e + (v + omega * e) * dt) * decay, (v - omega * (v + omega * e) * dt) * decay];
  }

  // Moves the camera toward the face, or puts it there at once. Returns the crop with its dead zone.
  function stepCamera(dt, atOnce) {
    const aspect = shape === "rect" ? SENSOR_ASPECT : 1;
    const fullW = aspect / SENSOR_ASPECT, fullH = 1; // of the largest crop
    const inside = (v, size) => clamp(v, size * 0.5, 1 - size * 0.5);

    const zoom = clamp(FACE_HEIGHT / face.h, 1, MAX_ZOOM);
    const wantedX = inside(face.x, fullW / zoom);
    const wantedY = inside(face.y + (0.5 - FACE_LINE) * (fullH / zoom), fullH / zoom);
    if (atOnce) Object.assign(camera, { x: wantedX, y: wantedY, zoom, vx: 0, vy: 0, vz: 0, recentering: false });
    const deadZone = DEAD_ZONE * (fullW / camera.zoom);

    if (!atOnce) {
      const dx = wantedX - camera.x, dy = wantedY - camera.y;
      const distance = Math.hypot(dx, dy);
      let targetX = camera.x, targetY = camera.y;
      if (camera.recentering || distance > deadZone) {
        const pull = camera.recentering ? 1 : (distance - deadZone) / distance;
        targetX += dx * pull;
        targetY += dy * pull;
        if (distance < SETTLED) camera.recentering = false;
      }
      [camera.x, camera.vx] = stepSpring(camera.x, camera.vx, targetX, PAN_SECONDS, dt);
      [camera.y, camera.vy] = stepSpring(camera.y, camera.vy, targetY, PAN_SECONDS, dt);
      [camera.zoom, camera.vz] = stepSpring(camera.zoom, camera.vz, zoom, ZOOM_SECONDS, dt);
    }

    const w = fullW / camera.zoom, h = fullH / camera.zoom;
    const x = inside(camera.x, w), y = inside(camera.y, h);
    if (x !== camera.x) Object.assign(camera, { x, vx: 0 });
    if (y !== camera.y) Object.assign(camera, { y, vy: 0 });
    return { x: x - w * 0.5, y: y - h * 0.5, w, h, deadZone };
  }

  function fillBackground(c, width, height, from, to) {
    const background = c.createLinearGradient(0, 0, width, height);
    background.addColorStop(0, from);
    background.addColorStop(1, to);
    c.fillStyle = background;
    c.fillRect(0, 0, width, height);
  }

  // The whole picture of the sensor, with the crop and its dead zone.
  function drawSensor(crop) {
    const c = sensorCanvas.getContext("2d");
    const { width, height } = sensorCanvas;
    const box = [crop.x * width, crop.y * height, crop.w * width, crop.h * height];
    c.clearRect(0, 0, width, height);
    fillBackground(c, width, height, "#0b1326", "#0f172a");

    c.strokeStyle = "rgba(148, 163, 184, 0.08)";
    c.lineWidth = 1;
    const gridLine = (x0, y0, x1, y1) => {
      c.beginPath();
      c.moveTo(x0, y0);
      c.lineTo(x1, y1);
      c.stroke();
    };
    for (let i = 1; i < 6; i++) gridLine((width / 6) * i, 0, (width / 6) * i, height);
    for (let i = 1; i < 4; i++) gridLine(0, (height / 4) * i, width, (height / 4) * i);

    drawStylizedPerson(c, face.x * width, face.y * height, face.h * height, true);

    c.save(); // dim what is outside the crop
    c.fillStyle = "rgba(2, 6, 23, 0.56)";
    c.beginPath();
    c.rect(0, 0, width, height);
    c.rect(...box);
    c.fill("evenodd");
    c.restore();

    c.strokeStyle = "#38bdf8";
    c.lineWidth = 2.4;
    c.strokeRect(...box);

    c.strokeStyle = "rgba(251, 191, 36, 0.55)";
    c.setLineDash([4, 4]);
    c.lineWidth = 1.2;
    c.beginPath();
    c.arc(camera.x * width, camera.y * height, crop.deadZone * width, 0, Math.PI * 2);
    c.stroke();
    c.setLineDash([]);

    c.fillStyle = "rgba(15, 23, 42, 0.8)";
    c.fillRect(10, 10, 224, 24);
    c.fillStyle = "#e2e8f0";
    c.font = "600 11px ui-monospace, monospace";
    c.fillText("V4L2 SENSOR (Move cursor)", 18, 26);
  }

  // Outline of the moving shapes: simpler than the masks of the app, which the next tab shows.
  function shapeRadius(angle, vx, vy) {
    const speed = Math.hypot(vx, vy);
    if (shape === "fluid") {
      const slosh = Math.cos(angle) * vx + Math.sin(angle) * vy;
      return 1 + 0.055 * Math.sin(3 * angle + phase * 1.4) + 0.032 * Math.cos(5 * angle - phase * 1.9) - slosh * 0.09;
    }
    if (shape === "flame") {
      const up = Math.max(0, -Math.sin(angle) - Math.cos(angle) * vx * 0.55);
      const flicker = 0.5 + 0.5 * Math.sin(4 * angle - phase * 3.8);
      return 1 + Math.pow(up, 1.5) * (0.2 + speed * 0.22) * (0.65 + 0.55 * flicker) + 0.03 * Math.sin(7 * angle + phase * 4.5);
    }
    const behind = Math.max(0, Math.cos(angle - (Math.atan2(vy, vx) + Math.PI)));
    const tail = speed > 0.05 ? Math.pow(behind, 2) * speed * 0.26 : 0;
    const spikes = 0.5 + 0.5 * Math.sin(6 * angle - phase * 4.8);
    return 1 + (0.06 + speed * 0.1) * spikes + tail;
  }

  function traceShape(c, cx, cy, size) {
    const POINTS = 84;
    const vx = clamp(camera.vx * 2.5, -1, 1), vy = clamp(camera.vy * 2.5, -1, 1);
    const r0 = size * (shape === "fluid" ? 0.43 : 0.37);
    c.beginPath();
    for (let i = 0; i <= POINTS; i++) {
      const angle = (i / POINTS) * Math.PI * 2;
      const r = r0 * shapeRadius(angle, vx, vy);
      const x = cx + Math.cos(angle) * r, y = cy + Math.sin(angle) * r;
      if (i === 0) c.moveTo(x, y);
      else c.lineTo(x, y);
    }
    c.closePath();
  }

  // The framed picture, in the chosen shape.
  function drawOutput(crop) {
    const c = outputCanvas.getContext("2d");
    const { width, height } = outputCanvas;
    const size = Math.min(width, height);
    const cx = width * 0.5, cy = height * (shape === "flame" ? 0.54 : 0.5);
    const burning = shape === "flame" || shape === "fireball";
    const traceCircle = () => {
      c.beginPath();
      c.arc(cx, cy, size * 0.45, 0, Math.PI * 2);
    };

    c.clearRect(0, 0, width, height);
    c.save();
    if (burning) {
      const glow = c.createRadialGradient(cx, cy, size * 0.28, cx, cy, size * 0.54);
      glow.addColorStop(0, "rgba(255, 204, 64, 0.55)");
      glow.addColorStop(0.55, "rgba(255, 102, 20, 0.32)");
      glow.addColorStop(1, "rgba(214, 28, 18, 0)");
      c.fillStyle = glow;
      c.fillRect(0, 0, width, height);
    }
    if (shape === "circle") {
      traceCircle();
      c.clip();
    } else if (shape !== "rect") {
      traceShape(c, cx, cy, size);
      c.clip();
    }
    fillBackground(c, width, height, "#101b36", "#0b1120");

    // A square crop is shown in the middle of the wide canvas.
    const viewW = shape === "rect" ? width : size, viewH = shape === "rect" ? height : size;
    drawStylizedPerson(
      c,
      (width - viewW) * 0.5 + ((face.x - crop.x) / crop.w) * viewW,
      (height - viewH) * 0.5 + ((face.y - crop.y) / crop.h) * viewH,
      (face.h / crop.h) * viewH,
      false
    );
    c.restore();

    if (shape === "circle") {
      c.strokeStyle = "rgba(56, 189, 248, 0.6)";
      c.lineWidth = 2.5;
      traceCircle();
      c.stroke();
    } else if (burning) {
      c.save();
      c.globalCompositeOperation = "lighter";
      c.shadowBlur = 0;
      c.lineJoin = "round";
      c.lineCap = "round";
      traceShape(c, cx, cy, size);
      for (const [color, lineWidth] of [
        ["rgba(255, 72, 16, 0.20)", 18], ["rgba(255, 72, 16, 0.34)", 11], ["rgba(255, 102, 20, 0.72)", 5.5],
        ["rgba(255, 204, 64, 0.88)", 2.8], ["rgba(255, 250, 224, 0.94)", 1.4]
      ]) {
        c.strokeStyle = color;
        c.lineWidth = lineWidth;
        c.stroke();
      }
      c.restore();
    }
  }

  function updateStats(crop) {
    const show = (el, text) => {
      if (el.textContent !== text) el.textContent = text;
    };
    show(zoomStat, `${camera.zoom.toFixed(2)}×`);
    show(cropStat, `${Math.round(crop.w * SENSOR_WIDTH)}×${Math.round(crop.h * SENSOR_HEIGHT)}`);
    show(anchorStat, `(${camera.x.toFixed(2)}, ${camera.y.toFixed(2)})`);
  }

  function draw(now, dt, still) {
    if (!still) {
      phase += dt * 2.2;
      updateSway(now);
    }
    const crop = stepCamera(dt, still);
    drawSensor(crop);
    drawOutput(crop);
    updateStats(crop);
  }

  sensorCanvas.addEventListener("pointermove", onPointer);
  sensorCanvas.addEventListener("pointerdown", onPointer);
  sensorCanvas.addEventListener("pointerleave", onPointerGone);
  sensorCanvas.addEventListener("pointercancel", onPointerGone);
  sensorCanvas.addEventListener("pointerup", (e) => {
    if (e.pointerType !== "mouse") holdFace();
  });
  sizeSlider.addEventListener("input", () => {
    face.h = Number(sizeSlider.value);
    loop.redraw();
  });
  shapeBtns.forEach((btn) => btn.addEventListener("click", () => {
    shape = btn.dataset.gimbalShape;
    choose(shapeBtns, btn);
    loop.redraw();
  }));
  document.getElementById("gimbal-recenter").addEventListener("click", () => {
    face.x = 0.5;
    face.y = 0.46;
    holdFace();
    camera.recentering = true;
    loop.redraw();
  });

  return {
    releasePointer,
    setActive(on, reduced) {
      if (!on) releasePointer();
      loop.setActive(on, reduced);
    }
  };
}
