// Gesture reaction preview for the site, with the drawing code of the app's /reactions page
// (flat_reactions.js). The art is the part of the app's /emoji/art.json that the reactions use.
window.createSmartcamVfx = function createSmartcamVfx(canvas) {
  const ctx = canvas.getContext("2d", { alpha: true });
  let paused = false;

  function resize() {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.round(rect.width * dpr), h = Math.round(rect.height * dpr);
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
  }
  resize();

  if (typeof ResizeObserver !== "undefined") new ResizeObserver(resize).observe(canvas);
  window.addEventListener("resize", resize);

  const art = {"outlines":[[-50,-23,-49.9,-25.8,-49.4,-28.6,-48.7,-31.3,-47.7,-34,-46.4,-36.5,-44.8,-38.9,-43.1,-41.1,-41.1,-43.1,-38.9,-44.8,-36.5,-46.4,-34,-47.7,-31.3,-48.7,-28.6,-49.4,-25.8,-49.9,-23,-50,23,-50,25.8,-49.9,28.6,-49.4,31.3,-48.7,34,-47.7,36.5,-46.4,38.9,-44.8,41.1,-43.1,43.1,-41.1,44.8,-38.9,46.4,-36.5,47.7,-34,48.7,-31.3,49.4,-28.6,49.9,-25.8,50,-23,50,23,49.9,25.8,49.4,28.6,48.7,31.3,47.7,34,46.4,36.5,44.8,38.9,43.1,41.1,41.1,43.1,38.9,44.8,36.5,46.4,34,47.7,31.3,48.7,28.6,49.4,25.8,49.9,23,50,-23,50,-25.8,49.9,-28.6,49.4,-31.3,48.7,-34,47.7,-36.5,46.4,-38.9,44.8,-41.1,43.1,-43.1,41.1,-44.8,38.9,-46.4,36.5,-47.7,34,-48.7,31.3,-49.4,28.6,-49.9,25.8,-50,23],[-49.9,-2.5,-49.5,-7.3,-48.5,-12.1,-47.1,-16.8,-45.2,-21.4,-42.9,-25.7,-40.2,-29.8,-37,-33.6,-33.6,-37,-29.8,-40.2,-25.7,-42.9,-21.4,-45.2,-16.8,-47.1,-12.1,-48.5,-7.3,-49.5,-2.5,-49.9,2.5,-49.9,7.3,-49.5,12.1,-48.5,16.8,-47.1,21.4,-45.2,25.7,-42.9,29.8,-40.2,33.6,-37,37,-33.6,40.2,-29.8,42.9,-25.7,45.2,-21.4,47.1,-16.8,48.5,-12.1,49.5,-7.3,49.9,-2.5,49.9,2.5,49.5,7.3,48.5,12.1,47.1,16.8,45.2,21.4,42.9,25.7,40.2,29.8,37,33.6,33.6,37,29.8,40.2,25.7,42.9,21.4,45.2,16.8,47.1,12.1,48.5,7.3,49.5,2.5,49.9,-2.5,49.9,-7.3,49.5,-12.1,48.5,-16.8,47.1,-21.4,45.2,-25.7,42.9,-29.8,40.2,-33.6,37,-37,33.6,-40.2,29.8,-42.9,25.7,-45.2,21.4,-47.1,16.8,-48.5,12.1,-49.5,7.3,-49.9,2.5],[-49.8,-23.2,-48.4,-28.8,-45.6,-33.9,-41.7,-38.3,-36.9,-41.8,-31.6,-44,-25.9,-45,-20.3,-44.7,-15.1,-43.2,-10.6,-40.6,-6.8,-37.3,-3.9,-33.7,-1.9,-30.2,-0.7,-27.1,-0.2,-24.8,0,-23.6,0,-23.6,0.2,-24.8,0.7,-27.1,1.9,-30.2,3.9,-33.7,6.8,-37.3,10.6,-40.6,15.1,-43.2,20.3,-44.7,25.9,-45,31.6,-44,36.9,-41.8,41.7,-38.3,45.6,-33.9,48.4,-28.8,49.8,-23.2,49.8,-17.4,48.4,-11.5,45.6,-5.8,41.7,-0.2,36.9,5.1,31.6,10.2,25.9,15.1,20.3,19.9,15.1,24.5,10.6,28.9,6.8,33,3.9,36.7,1.9,39.9,0.7,42.5,0.2,44.3,0,45.2,0,45.2,-0.2,44.3,-0.7,42.5,-1.9,39.9,-3.9,36.7,-6.8,33,-10.6,28.9,-15.1,24.5,-20.3,19.9,-25.9,15.1,-31.6,10.2,-36.9,5.1,-41.7,-0.2,-45.6,-5.8,-48.4,-11.5,-49.8,-17.4]]};
  const { EFFECTS, reactionShapes, fillShapes } = createFlatReactions(() => art.outlines);


  const effects = [];
  let rafId = null;

  function draw(now) {
    rafId = null;
    for (let i = effects.length - 1; i >= 0; i--) {
      if ((now - effects[i].start) * 0.001 >= EFFECTS[effects[i].kind][0]) effects.splice(i, 1);
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const scale = canvas.height / 100;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    for (const fx of effects) {
      const t = Math.max(0, now - fx.start) * 0.001;
      fillShapes(ctx, reactionShapes(fx.kind, t, fx.seed, canvas.width / scale, fx.ax, fx.ay), scale);
    }
    startLoop();
  }

  function startLoop() {
    if (rafId !== null || paused || document.hidden || effects.length === 0) return;
    rafId = requestAnimationFrame(draw);
  }

  function stopLoop() {
    if (rafId !== null) cancelAnimationFrame(rafId);
    rafId = null;
  }

  function clear() {
    effects.length = 0;
    stopLoop();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) clear();
  });

  return {
    resize,
    clear,
    pause() {
      paused = true;
      stopLoop();
    },
    resume() {
      paused = false;
      resize();
      startLoop();
    },
    trigger(kind) {
      if (paused || document.hidden || !Object.hasOwn(EFFECTS, kind)) return;
      resize();
      if (effects.length >= 3) effects.shift();
      const ax = 0.35 + Math.random() * 0.3;
      effects.push({ kind, start: performance.now(), seed: Math.floor(Math.random() * 0x7fffffff), ax, ay: 0.52 });
      startLoop();
    }
  };
};
