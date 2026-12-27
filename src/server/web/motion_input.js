// Movement of the person for the moving masks, as /api/framing/events reports it. Needs util.js.
// Writes phys.rawVx, phys.rawVy and phys.rawEnergy, the input of the smoothed movement.
function createMotionInput(phys, gain) {
  const MAX_SPEED = 1.5, MAX_ENERGY = 1.2;
  const STALE_MS = 450, FORGET_FACE_MS = 1000; // without an update
  const FADE_RATE = 6.5, STILL = 0.001;
  const FACE_SPEED = 1.4; // turns the speed of the face into about the same range as the app's motion

  let updatedAt = 0; // 0: no input
  let face = null; // { x, y, at }, for states without motion

  function reset() {
    phys.rawVx = 0;
    phys.rawVy = 0;
    phys.rawEnergy = 0;
    updatedAt = 0;
    face = null;
  }

  function set(vx, vy, energy, mirror) {
    phys.rawVx = clamp(vx * (mirror ? -1 : 1) * gain, -MAX_SPEED, MAX_SPEED);
    phys.rawVy = clamp(vy * gain, -MAX_SPEED, MAX_SPEED);
    phys.rawEnergy = clamp(energy * gain, 0, MAX_ENERGY);
  }

  return {
    reset,

    read(st, mirror) {
      const now = performance.now();
      if (st && st.motion && Number.isFinite(st.motion.energy)) {
        const { vx, vy, energy } = st.motion;
        set(Number.isFinite(vx) ? vx : 0, Number.isFinite(vy) ? vy : 0, energy, mirror);
        face = null;
      } else if (st && st.face && st.face.valid && Number.isFinite(st.face.x) && Number.isFinite(st.face.y)) {
        const { x, y } = st.face;
        if (face && now > face.at) {
          const dt = Math.max(0.01, (now - face.at) * 0.001);
          const vx = Math.tanh(((x - face.x) / dt) * FACE_SPEED), vy = Math.tanh(((y - face.y) / dt) * FACE_SPEED);
          set(vx, vy, Math.hypot(vx, vy), mirror);
        }
        face = { x, y, at: now };
      } else {
        reset();
        return;
      }
      updatedAt = now;
    },

    // Lets the movement run out when the updates pause.
    fadeWhenStale(now, dt) {
      if (updatedAt === 0 || now - updatedAt <= STALE_MS) return;
      const fade = Math.exp(-dt * FADE_RATE);
      phys.rawVx *= fade;
      phys.rawVy *= fade;
      phys.rawEnergy *= fade;
      if (phys.rawEnergy < STILL && Math.abs(phys.rawVx) < STILL && Math.abs(phys.rawVy) < STILL) {
        phys.rawVx = 0;
        phys.rawVy = 0;
        phys.rawEnergy = 0;
      }
      if (now - updatedAt > FORGET_FACE_MS) face = null;
    }
  };
}
