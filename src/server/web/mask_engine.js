// The moving fluid, flame and fireball masks of /camera, /mask and the site: movement, outline, flames
// and sparks. Needs util.js. Each user passes its own look, the numbers in which they differ.

const MASK_PALETTES = {
  fire: { core: [255, 250, 224], inner: [255, 204, 64], mid: [255, 102, 20], outer: [214, 28, 18], glow: [255, 72, 16] },
  blue: { core: [232, 252, 255], inner: [104, 226, 255], mid: [36, 134, 255], outer: [26, 48, 198], glow: [56, 189, 248] },
  plasma: { core: [255, 238, 255], inner: [250, 128, 255], mid: [168, 62, 255], outer: [88, 22, 196], glow: [192, 92, 255] },
  emerald: { core: [236, 255, 232], inner: [110, 255, 152], mid: [18, 206, 114], outer: [8, 116, 78], glow: [52, 211, 153] },
  void: { core: [244, 240, 255], inner: [184, 152, 255], mid: [108, 68, 232], outer: [52, 24, 136], glow: [139, 92, 246] }
};

// Strokes along the outline, one over the other: [color of the palette, opacity, width].
const PICTURE_RIM = { // around the camera picture
  fluid: [["glow", 0.14, 22], ["glow", 0.24, 13], ["mid", 0.56, 6.5], ["inner", 0.86, 3.2], ["core", 0.92, 1.5]],
  fire: [["glow", 0.20, 28], ["glow", 0.34, 17], ["mid", 0.72, 9.5], ["inner", 0.86, 4.6], ["core", 0.92, 2.0]]
};
const RING_RIM = { // a ring to put over any picture
  fluid: [["glow", 0.16, 24], ["glow", 0.28, 14], ["mid", 0.78, 7], ["inner", 0.90, 3.5], ["core", 0.95, 1.8]],
  fire: [["glow", 0.22, 30], ["glow", 0.36, 18], ["mid", 0.78, 10], ["inner", 0.90, 5], ["core", 0.95, 2.4]]
};

function rgba(c, a) {
  return `rgba(${c[0]},${c[1]},${c[2]},${clamp(a, 0, 1).toFixed(3)})`;
}

// Lets the movement input run out.
function fadeMotion(phys, dt) {
  const fade = Math.exp(-dt * 6.5);
  phys.rawVx *= fade;
  phys.rawVy *= fade;
  phys.rawEnergy *= fade;
}

function traceContour(c, pts) {
  c.beginPath();
  pts.forEach((p, i) => {
    if (i === 0) c.moveTo(p.x, p.y);
    else c.lineTo(p.x, p.y);
  });
  c.closePath();
}

// A frame, which the drawing functions take, is what step() returns together with pts, the outline as
// [{ theta, r, x, y }]. style is "fluid", "flame" or "fireball".
function createMaskEngine(look) {
  const MOVING = 0.02; // slower than this, a fireball has no direction

  // The raw values are the input; the others follow them smoothly.
  const phys = {
    rawVx: 0, rawVy: 0, rawEnergy: 0,
    vx: 0, vy: 0, energy: 0,
    surge: 0, // jumps up when the movement starts
    sloshX: 0, sloshY: 0, sloshVx: 0, sloshVy: 0, // the liquid, on a spring
    emoTarget: 0, emo: 0 // how strongly an emotion shows
  };
  let phase = 0; // time that runs faster during movement
  const particles = [];
  const glowSprites = new Map();

  function reset() {
    for (const key of Object.keys(phys)) phys[key] = 0;
    particles.length = 0;
  }

  // view: { style, palette, intensity, tempo, dpr, cx, cy, r0 }, and wobble for fluid. cx, cy and r0 are
  // the center and radius of the outline at rest.
  function step(dt, view) {
    const smooth = (seconds) => 1 - Math.exp(-dt / seconds);
    const energyBefore = phys.energy;
    const follow = smooth(0.075);
    phys.vx += (phys.rawVx - phys.vx) * follow;
    phys.vy += (phys.rawVy - phys.vy) * follow;
    phys.energy += (phys.rawEnergy - phys.energy) * smooth(phys.rawEnergy > phys.energy ? 0.055 : 0.28);
    phys.emo += (phys.emoTarget - phys.emo) * Math.min(1, dt * 4);
    phys.surge = Math.min(look.maxSurge, phys.surge * Math.exp(-dt / 0.32) + Math.max(0, phys.energy - energyBefore) * 2.8);

    const stiffness = 28, damping = 6.2;
    phys.sloshVx += ((phys.vx * 0.9 - phys.sloshX) * stiffness - phys.sloshVx * damping) * dt;
    phys.sloshVy += ((phys.vy * 0.9 - phys.sloshY) * stiffness - phys.sloshVy * damping) * dt;
    phys.sloshX = clamp(phys.sloshX + phys.sloshVx * dt, -1, 1);
    phys.sloshY = clamp(phys.sloshY + phys.sloshVy * dt, -1, 1);

    const act = Math.min(look.maxActivity, phys.energy + phys.emo * 0.45);
    phase += dt * view.tempo * (1 + act * 1.15);
    return {
      ...view, dt, act, t: phase,
      pal: MASK_PALETTES[view.palette],
      speed: Math.hypot(phys.vx, phys.vy),
      moveAngle: Math.atan2(phys.vy, phys.vx)
    };
  }

  // Smooth noise around the outline.
  function fbm(a, t) {
    return (
      0.52 * Math.sin(a * 3.0 + t * 2.7 + 0.4) +
      0.28 * Math.sin(a * 5.0 - t * 4.3 + 1.9) +
      0.14 * Math.sin(a * 8.0 + t * 6.1 + 3.2) +
      0.06 * Math.sin(a * 13.0 - t * 8.9 + 5.1)
    );
  }

  function fluidRadius(theta, { r0, t, act, wobble }) {
    const { squash, ripple, slosh, wobbleGain, waves } = look.fluid;
    let delta = 0;
    for (const [count, height, tempo, start] of waves) delta += height * Math.sin(count * theta + t * tempo + start);
    const toward = Math.cos(theta) * phys.sloshX + Math.sin(theta) * phys.sloshY;
    const flatten = (toward * toward - 0.35 * (phys.sloshX * phys.sloshX + phys.sloshY * phys.sloshY)) * squash;
    const ripples = act * ripple * Math.sin(8 * theta - t * 6.8 + toward * 5);
    const effWobble = wobble * (1 + act * wobbleGain + phys.emo * 0.5);
    return r0 * (1 + effWobble * delta - toward * slosh + flatten + ripples);
  }

  function flameRadius(theta, { r0, t, act, intensity }) {
    const { body, rise, turbulence, flicker, flickerGain } = look.flame;
    const ct = Math.cos(theta), st = Math.sin(theta);
    // The flame rises, bent against the movement.
    const windX = -phys.vx * 0.85, windY = -1 - phys.vy * 0.35;
    const windLen = Math.hypot(windX, windY) || 1;
    const wx = windX / windLen, wy = windY / windLen;
    const crown = Math.pow(Math.max(0, ct * wx + st * wy), 1.55);
    const turb = fbm(theta - wx * 0.45, t * (1.55 + act * 1.15));
    const tongue = Math.pow(Math.max(0, 0.5 + 0.5 * Math.sin(theta * 4 + Math.sin(t * 2.4) * 1.2 - t * 3.1)), 1.6);
    const sides = flicker * (1 + act * flickerGain) * fbm(theta * 2 + 1.4, t * 2.1);
    const top = crown * (rise[0] + rise[1] * act + rise[2] * phys.surge) * intensity * (0.62 + 0.55 * tongue + turbulence * turb);
    return r0 * (body(t, Math.max(0, -st), phys.surge) + sides + top);
  }

  function fireballRadius(theta, { r0, t, act, speed, moveAngle, intensity }) {
    const { tail, tailFlicker, bow, corona, surge } = look.fireball;
    const moving = speed > MOVING;
    const behind = moving ? Math.max(0, Math.cos(theta - (moveAngle + Math.PI))) : 0;
    const ahead = moving ? Math.max(0, Math.cos(theta - moveAngle)) : 0;
    const streak = Math.pow(behind, 2.1) * Math.min(1, speed * 1.15) * (tail[0] + tail[1] * phys.surge) * intensity;
    const pressed = Math.pow(ahead, 2) * Math.min(bow.max, speed * bow.gain);
    const turb = fbm(theta, t * (1.9 + act * 1.4));
    const spikes = Math.pow(Math.max(0, 0.5 + 0.5 * Math.sin(theta * 6 - t * 4.5 + turb * 1.6)), 2.2);
    const fire = (corona[0] + corona[1] * act + corona[2] * phys.surge) * intensity * (0.45 + 0.55 * spikes + 0.35 * turb);
    const flickering = streak * (tailFlicker[0] + tailFlicker[1] * Math.sin(theta * 7 - t * 7.5 + turb * 2));
    return r0 * (1 + surge * phys.surge - pressed + fire + flickering);
  }

  const RADIUS = { fluid: fluidRadius, flame: flameRadius, fireball: fireballRadius };

  function contour(f, radius = RADIUS[f.style]) {
    return Array.from({ length: look.points }, (_, i) => {
      const theta = (i / look.points) * Math.PI * 2;
      const r = radius(theta, f);
      return { theta, r, x: f.cx + Math.cos(theta) * r, y: f.cy + Math.sin(theta) * r };
    });
  }

  // Flames that lick outward from points of the outline. Not for fluid.
  function drawTongues(c, { style, pts, r0, t, act, speed, intensity, pal }) {
    const { length, base, stops } = look.tongues;
    const ball = style === "fireball";
    const count = ball ? 32 : 24;
    const outward = ball ? 0.65 : 0.42, bend = ball ? 0.75 : 0.95;
    const windX = -phys.vx * 0.95;
    const windY = ball ? -0.38 - phys.vy * 0.95 : -1.05 - phys.vy * 0.45;

    c.save();
    c.globalCompositeOperation = "lighter";
    for (let k = 0; k < count; k++) {
      const i = Math.floor((k * pts.length) / count);
      const p = pts[i];
      const nx = Math.cos(p.theta), ny = Math.sin(p.theta);
      const tx = -ny, ty = nx;

      let weight; // a flame burns upward, a fireball all around and more at its tail
      if (ball) {
        const behind = speed > MOVING ? Math.max(0, -(nx * phys.vx + ny * phys.vy) / Math.max(0.15, speed)) : 0;
        weight = 0.58 + 0.95 * Math.pow(behind, 1.5) * Math.min(1, speed * 1.2);
      } else {
        weight = 0.25 + 1.05 * Math.pow(Math.max(0, -ny), 1.1);
      }
      const flicker = 0.55 + 0.45 * Math.sin(p.theta * 5 + t * 5.8 + i * 1.7) * Math.cos(t * 3.1 - i * 0.9);
      const len = r0 * (length[0] + length[1] * act + 0.16 * phys.surge) * intensity * weight * flicker;
      if (len < 3) continue;

      const half = r0 * (base[0] + base[1] * flicker); // of the width at the outline
      const dirX = nx * outward + windX * bend, dirY = ny * outward + windY * bend;
      const dirLen = Math.hypot(dirX, dirY) || 1;
      const ux = dirX / dirLen, uy = dirY / dirLen;
      const sway = Math.sin(t * 7.2 + i * 2.3) * len * 0.22;
      const tipX = p.x + ux * len + tx * sway, tipY = p.y + uy * len + ty * sway;
      const midX = p.x + ux * len * 0.52 - tx * sway * 0.4, midY = p.y + uy * len * 0.52 - ty * sway * 0.4;

      const grad = c.createLinearGradient(p.x, p.y, tipX, tipY);
      for (const [at, color, alpha, gain] of stops) grad.addColorStop(at, rgba(pal[color], alpha + gain * act));
      grad.addColorStop(1, rgba(pal.outer, 0));
      c.fillStyle = grad;
      c.beginPath();
      c.moveTo(p.x - tx * half, p.y - ty * half);
      c.quadraticCurveTo(midX - tx * half * 0.55, midY - ty * half * 0.55, tipX, tipY);
      c.quadraticCurveTo(midX + tx * half * 0.55, midY + ty * half * 0.55, p.x + tx * half, p.y + ty * half);
      c.closePath();
      c.fill();
    }
    c.restore();
  }

  // Sparks of the fires, drops of the fluid. The order of the Math.random() calls is part of the look.
  function spawnParticles({ style, pts, r0, dt, dpr, act, intensity }) {
    const { rate, out, windX, lift, fall, windY, size, sizeScale, life } = look.particles;
    const fluid = style === "fluid", flame = style === "flame";
    const outward = style === "fireball" ? 0.9 : 0.45;
    const kind = fluid ? "fluid" : "fire";
    const wanted = (rate[kind][0] + rate[kind][1] * act + rate[kind][2] * phys.surge) * dt;
    const count = Math.floor(wanted) + (Math.random() < wanted % 1 ? 1 : 0);
    for (let n = 0; n < count; n++) {
      const p = pts[Math.floor(Math.random() * pts.length)];
      const nx = Math.cos(p.theta), ny = Math.sin(p.theta);
      if (flame && ny > 0.45 && Math.random() < 0.72) continue; // few at the bottom

      const speed = r0 * (out[0] + Math.random() * out[1] + act * out[2] + phys.surge * out[3]);
      const vx = nx * speed * outward + -phys.vx * r0 * (windX[0] + Math.random() * windX[1]);
      const up = flame ? -r0 * (lift[0] + Math.random() * lift[1]) : -r0 * fall;
      const vy = ny * speed * outward + (up - phys.vy * r0 * windY);
      if (particles.length >= look.particles.max) particles.shift();
      particles.push({
        x: p.x, y: p.y, vx, vy, age: 0,
        size: (size[kind][0] + Math.random() * size[kind][1]) * dpr * (sizeScale[0] + sizeScale[1] * intensity),
        life: life[kind][0] + Math.random() * life[kind][1],
        seed: Math.random() * 6.283
      });
    }
  }

  function glowSprite(palette) {
    let sprite = glowSprites.get(palette);
    if (sprite) return sprite;
    const pal = MASK_PALETTES[palette], size = 64, half = size / 2;
    sprite = document.createElement("canvas");
    sprite.width = size;
    sprite.height = size;
    const g = sprite.getContext("2d");
    const grad = g.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0, rgba(pal.core, 1));
    grad.addColorStop(look.particles.glowStop[0], rgba(pal.inner, look.particles.glowStop[1]));
    grad.addColorStop(1, rgba(pal.outer, 0));
    g.fillStyle = grad;
    g.fillRect(0, 0, size, size);
    glowSprites.set(palette, sprite);
    return sprite;
  }

  // Moves and draws the particles; white is for an alpha mask.
  function drawParticles(c, { style, palette, pal, r0, dt, t }, white = false) {
    if (particles.length === 0) return;
    const { drag, pull, rise, glowRadius } = look.particles;
    const fluid = style === "fluid";
    const slow = Math.exp(-dt * (fluid ? drag.fluid : drag.fire));
    const sprite = white ? null : glowSprite(palette);
    c.save();
    if (!white) c.globalCompositeOperation = "lighter";
    for (let i = particles.length - 1; i >= 0; i--) {
      const pt = particles[i];
      pt.age += dt;
      if (pt.age >= pt.life) {
        particles.splice(i, 1);
        continue;
      }
      const k = pt.age / pt.life;
      pt.vx = pt.vx * slow + Math.sin(t * 6 + pt.seed) * r0 * 0.35 * dt - phys.vx * r0 * pull * dt;
      pt.vy = pt.vy * slow + (fluid ? 0 : -r0 * rise * dt) - phys.vy * r0 * 0.6 * dt;
      pt.x += pt.vx * dt;
      pt.y += pt.vy * dt;

      const alpha = Math.sin(Math.min(1, k * 4) * Math.PI * 0.5) * Math.pow(1 - k, 1.35);
      const radius = Math.max(0.8, pt.size * (1 - k * 0.65));
      if (white) {
        c.fillStyle = rgba([255, 255, 255], alpha);
        c.beginPath();
        c.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
        c.fill();
        continue;
      }
      // A streak along its way, and a glow.
      c.globalAlpha = 1;
      c.strokeStyle = rgba(k < 0.35 ? pal.core : k < 0.7 ? pal.inner : pal.mid, alpha * 0.9);
      c.lineWidth = radius * 0.95;
      c.lineCap = "round";
      c.beginPath();
      c.moveTo(pt.x - pt.vx * 0.032, pt.y - pt.vy * 0.032);
      c.lineTo(pt.x, pt.y);
      c.stroke();
      const glow = radius * glowRadius;
      c.globalAlpha = alpha;
      c.drawImage(sprite, pt.x - glow, pt.y - glow, glow * 2, glow * 2);
    }
    c.restore();
  }

  // Strokes the current path. The glow swells with the movement; the core keeps its width.
  function strokeRim(c, { act, dpr, intensity, pal }, strokes) {
    const swell = (1 + 0.45 * act) * dpr * intensity;
    for (const [color, alpha, width] of strokes) {
      c.strokeStyle = rgba(pal[color], alpha);
      c.lineWidth = color === "glow" ? width * swell : color === "core" ? width * dpr : width * dpr * intensity;
      c.stroke();
    }
  }

  // Layers of light instead of shadowBlur, which is too slow in OBS.
  function beginRim(c, f, rim) {
    c.save();
    c.globalCompositeOperation = "lighter";
    c.shadowBlur = 0;
    c.lineJoin = "round";
    c.lineCap = "round";
    traceContour(c, f.pts);
    strokeRim(c, f, f.style === "fluid" ? rim.fluid : rim.fire);
  }

  // The rim around a picture, with a bright arc in front of a moving fireball.
  function drawPictureRim(c, f) {
    beginRim(c, f, PICTURE_RIM);
    const { speed, dpr, pal, moveAngle } = f;
    if (f.style === "fireball" && speed > 0.14) {
      c.strokeStyle = rgba(pal.glow, Math.min(0.32, speed * 0.35));
      c.lineWidth = (10 + speed * 8) * dpr;
      c.beginPath();
      c.arc(f.cx, f.cy, f.r0 * 0.98, moveAngle - 0.68, moveAngle + 0.68);
      c.stroke();

      c.strokeStyle = rgba(pal.core, Math.min(0.8, speed * 0.8));
      c.lineWidth = (3.5 + speed * 4) * dpr;
      c.stroke();
    }
    c.restore();
  }

  // The rim of a ring, whose inside becomes transparent whatever was drawn there before.
  function drawHollowRim(c, f) {
    beginRim(c, f, RING_RIM);
    c.restore();

    const inset = (f.style === "fluid" ? 3 : 4.5) * f.dpr;
    c.save();
    c.globalCompositeOperation = "destination-out";
    traceContour(c, f.pts.map(({ theta, r }) => {
      const inner = Math.max(0, r - inset);
      return { x: f.cx + Math.cos(theta) * inner, y: f.cy + Math.sin(theta) * inner };
    }));
    c.fillStyle = "#000";
    c.fill();
    c.restore();
  }

  // White where the picture is visible, for the mask filters of OBS.
  function drawWhiteMask(c, f) {
    c.save();
    traceContour(c, f.pts);
    c.fillStyle = "#ffffff";
    c.fill();
    drawParticles(c, f, true);
    c.restore();
  }

  return {
    phys, reset, step, contour, fluidRadius,
    clearParticles() { particles.length = 0; },
    spawnParticles, drawParticles, drawTongues, strokeRim, drawPictureRim, drawHollowRim, drawWhiteMask
  };
}
