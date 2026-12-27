// Helpers for the demos of the playground.

// Marks one button of a group as chosen.
function choose(buttons, chosen, className = "on") {
  buttons.forEach((b) => {
    b.classList.toggle(className, b === chosen);
    b.setAttribute("aria-pressed", b === chosen ? "true" : "false");
  });
}

// Calls draw(now, dt, still) for every frame while the demo is active. With reduced motion it draws a
// still picture instead, and a new one only on redraw() or scheduleRedraw().
function createDemoLoop(draw) {
  const STILL_DT = 0.016;
  let active = false;
  let still = false;
  let raf = null;
  let last = 0;

  function cancel() {
    if (raf !== null) cancelAnimationFrame(raf);
    raf = null;
  }

  function tick(now) {
    raf = null;
    const dt = clamp((now - last) * 0.001, 0.001, 0.05);
    last = now;
    draw(now, dt, false);
    raf = requestAnimationFrame(tick);
  }

  function redraw() {
    if (active && still) draw(performance.now(), STILL_DT, true);
  }

  return {
    redraw,
    // The same in the next frame, for events that come more often.
    scheduleRedraw() {
      if (!active || !still || raf !== null) return;
      raf = requestAnimationFrame((now) => {
        raf = null;
        draw(now, STILL_DT, true);
      });
    },
    setActive(on, reducedMotion) {
      if (!on || reducedMotion || still) cancel();
      active = on;
      still = reducedMotion;
      if (!active) return;
      if (still) {
        redraw();
      } else if (raf === null) {
        last = performance.now();
        raf = requestAnimationFrame(tick);
      }
    }
  };
}

// A presenter made of a few shapes; h is the height of the face.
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
