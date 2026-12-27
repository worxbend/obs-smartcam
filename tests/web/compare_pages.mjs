// Plays the same scenes on two versions of the overlay pages and compares everything they do: canvas
// calls, styles, texts, connections and requests. Run it before and after a refactor.
// Usage: node compare_pages.mjs <old dir> <new dir> [page...]   (directories with <page>.html files)
// The files must be complete pages, as cmake -DPAGES_DIR=<dir> -P cmake/embed_web.cmake writes them.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { loadPage, settle } from "./page_harness.mjs";

const combine = (...lists) => lists.reduce((all, list) => all.flatMap((a) => list.map((b) => [a, b].filter(Boolean).join("&"))), [""]);
const PALETTES = ["fire", "blue", "plasma", "emerald", "void", " FIRE ", "unknown"];

// Every style, mode and option a page accepts, plus values it must reject.
export const QUERIES = {
  camera: [
    ...combine(["", "shape=circle", "shape=rounded", "shape=fluid", "shape=flame", "shape=fireball"], ["", "border=0", "border=1"]),
    ...combine(["shape=fluid&border=1", "shape=flame", "shape=fireball"], [
      "mirror=1", "debug=1&mirror=1", "motion=0", "motionGain=2.5", "motionGain=0", "speed=3", "speed=99", "wobble=0.2",
      "intensity=2", "intensity=0", "blobRadius=0.3", "blobRadius=9", "speed=abc&wobble=&intensity=%20", "fit=contain"
    ]),
    ...PALETTES.map((p) => `shape=fireball&palette=${encodeURIComponent(p)}`),
    "shape=fluid&border=1&palette=nope", "shape=FLAME", "shape=star", "debug=1", "mirror=1", "fit=contain",
    "radius=30", "radius=0", "radius=x", "radius=1e9", "shape=rounded&radius=50", "shape=rounded&radius=-4", "shape=circle&radius=9"
  ],
  mask: [
    ...combine(["style=fluid", "style=flame", "style=fireball"], ["mode=mask", "mode=ring", "mode=fire"],
               ["", "feather=8"], ["", "reactive=1"]),
    ...combine(["style=fluid", "style=flame&mode=ring", "style=fireball"], [
      "mirror=1", "debug=1&reactive=1", "preview=1", "motion=0", "motionGain=2.5", "speed=3", "wobble=0.2", "radius=0.2",
      "radius=5", "intensity=2", "speed=abc&wobble=&intensity=%20&feather=-3&radius=x"
    ]),
    ...PALETTES.map((p) => `style=fireball&palette=${encodeURIComponent(p)}`),
    ...["full", "solid", "border", "frame", "overlay", "nope"].map((m) => `style=flame&mode=${m}`),
    "", "style=FIREBALL", "style=star", "style=fluid&palette=nope", "feather=999", "debug=1&preview=1&mode=ring"
  ],
  emotion: ["", "track=1", "track=1&framed=1", "track=1&framed=1&mirror=1", "track=1&mirror=1", "label=1", "debug=1",
            "style=unicode", "style=unicode&label=1&track=1&debug=1", "track=1&framed=1&mirror=1&label=1&debug=1"],
  reactions: ["", "framed=1", "mirror=1", "framed=1&mirror=1", "debug=1", "framed=1&mirror=1&debug=1"]
};

const FRAMING = "/api/framing/events", EMOTION = "/api/emotion/events", REACTIONS = "/api/reactions/events";
const EMOTIONS = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise", "Unknown"];
const KINDS = ["thumbs_up", "thumbs_down", "balloons", "confetti", "fireworks", "rain", "hearts", "lasers", "none", "unknown"];

const framing = (more) => ({
  camera_enabled: true, auto_frame: true, tracking: true, holding: false, zoom: 1.5,
  crop: { x: 0.1, y: 0.2, w: 0.6, h: 0.6 }, face: { valid: true, x: 0.45, y: 0.4, w: 0.2, h: 0.3 },
  motion: { vx: 0, vy: 0, energy: 0 }, ...more
});
const emotion = (more) => ({
  enabled: true, visible: true, calibrating: false, emotion: "Happiness", confidence: 0.83, has_va: true, valence: 0.5,
  arousal: -0.2, seq: 7, box: { valid: true, x: 0.4, y: 0.5, w: 0.2, h: 0.3 },
  framed_box: { valid: true, x: 0.6, y: 0.45, w: 0.3, h: 0.4 }, ...more
});
const reaction = (id, kind, more) => ({
  enabled: true, active: true, reaction: kind, trigger_id: id, hands: 1, poses: ["thumbs_up"], candidate: "none",
  progress: 0.4, anchor: { x: 0.2, y: 0.7 }, framed_anchor: { x: 0.3, y: 0.6 }, ...more
});
const BAD_STATES = [
  "not json", "null", "5", "[]", "{}", '{"motion":{"energy":1e999,"vx":1},"zoom":"big","crop":{"x":null},"face":{"valid":true,"x":null}}',
  '{"motion":{"energy":0.5,"vx":"a","vy":1e999}}', '{"motion":null,"face":{"valid":false}}',
  '{"enabled":true,"visible":true,"emotion":5,"confidence":1e999,"valence":"x","box":{"valid":true,"x":null}}',
  '{"enabled":true,"active":true,"trigger_id":"9","reaction":"rain"}', '{"enabled":false,"visible":true}',
  '{"enabled":true,"calibrating":true,"visible":false}', '{"camera_enabled":false}', '{"camera_enabled":true}'
];

const send = (page, url, state) => page.openSources(url).forEach((s) => s.send(state));
const all = (page, action) => page.openSources().forEach((s) => s[action]());
const camera = (page, event) => {
  if (page.document.getElementById("cam")) page.get("cam")[event]?.();
};

// The scene as [name, action on one page] pairs. Several hundred frames, with even, slow and very late ones.
function* scene() {
  yield ["at rest before connecting", (p) => p.advance(300)];
  yield ["connected", (p) => {
    all(p, "open");
    if (p.document.getElementById("cam")) Object.assign(p.get("cam"), { naturalWidth: 720, naturalHeight: 960 });
    camera(p, "onload");
  }];
  yield ["first states", (p) => {
    send(p, FRAMING, framing());
    send(p, EMOTION, emotion());
    send(p, REACTIONS, reaction(5, "none", { active: false }));
    p.advance(300);
  }];
  for (let i = 0; i < 24; i++) {
    yield [`strong movement ${i}`, (p) => {
      const vx = 1.8 * Math.sin(i * 0.7), vy = 1.2 * Math.cos(i * 0.5);
      send(p, FRAMING, framing({ tracking: i % 3 > 0, holding: i % 3 === 0, motion: { vx, vy, energy: Math.hypot(vx, vy) } }));
      send(p, EMOTION, emotion({ emotion: EMOTIONS[i % EMOTIONS.length], confidence: (i % 10) / 9 }));
      send(p, REACTIONS, reaction(6 + (i >> 1), KINDS[(i >> 1) % KINDS.length]));
      p.advance(100, i % 8 === 7 ? 70 : undefined);
    }];
  }
  for (let i = 0; i < 12; i++) {
    yield [`movement of the face only ${i}`, (p) => {
      const face = { valid: true, x: 0.5 + 0.3 * Math.sin(i), y: 0.5 + 0.1 * Math.cos(i), w: 0.2, h: 0.3 };
      send(p, FRAMING, framing({ motion: undefined, face, auto_frame: i % 2 > 0 }));
      send(p, EMOTION, emotion({ framed_box: { valid: false }, visible: i !== 5 }));
      p.advance(66);
    }];
  }
  yield ["updates stop", (p) => p.advance(400)];
  yield ["movement decays", (p) => p.advance(1500)];
  for (const state of BAD_STATES) {
    yield [`bad state ${state}`, (p) => {
      for (const s of p.openSources()) s.send(state);
      p.advance(50);
    }];
  }
  yield ["pointer moves", (p) => {
    for (let i = 0; i < 12; i++) {
      p.window.fire("pointermove", { clientX: 40 * i, clientY: 200 + 90 * Math.sin(i) });
      p.advance(33);
      send(p, FRAMING, framing({ motion: { vx: -1, vy: 0, energy: 1 } }));
    }
    p.advance(250);
  }];
  yield ["pointer leaves", (p) => {
    p.document.documentElement.fire("pointerleave");
    p.advance(100);
    p.window.fire("pointermove", { clientX: 10, clientY: 10 });
    p.advance(900);
  }];
  for (const key of ["m", "p", "r", "c", "s", "v", "P", "1", "s", "2", "V", "M", "3", "S", "v", "4", "s", "5", "s", "6", "7", "s", "8", "0", "x"]) {
    yield [`key ${key}`, (p) => {
      p.key(key, { ctrlKey: true });
      p.key(key);
      send(p, FRAMING, framing({ motion: { vx: 1, vy: -0.4, energy: 0.9 } }));
      send(p, EMOTION, emotion());
      p.advance(120);
    }];
  }
  yield ["preview ends", (p) => {
    p.advance(5000, 100);
    send(p, EMOTION, emotion({ emotion: "Fear" }));
    p.advance(100);
  }];
  for (let i = 0; i < 6; i++) {
    yield [`server away ${i}`, (p) => {
      const lost = p.openSources();
      all(p, "fail");
      camera(p, "onerror");
      p.advance(200);
      for (const s of lost) { s.open(); s.send(framing({ motion: { vx: 1, vy: 1, energy: 1 } })); s.fail(); }
      p.advance(5200, 400);
    }];
  }
  yield ["server back", (p) => {
    all(p, "open");
    camera(p, "onload");
    send(p, FRAMING, framing({ motion: { vx: 1, vy: 0, energy: 1 } }));
    send(p, EMOTION, emotion());
    send(p, REACTIONS, reaction(1, "hearts"));
    p.advance(400);
  }];
  yield ["other size", (p) => { p.resize(1000, 700, 1.5); p.advance(200); }];
  yield ["hidden", (p) => { p.hide(); p.advance(3000); }];
  yield ["shown", (p) => { p.show(); all(p, "open"); p.advance(300); }];
  yield ["online", (p) => { all(p, "fail"); p.window.fire("online"); p.advance(300); }];
  yield ["into the back/forward cache", (p) => { p.window.fire("pagehide", { persisted: true }); p.advance(1000); }];
  yield ["back from it", (p) => {
    p.window.fire("pageshow", { persisted: true });
    all(p, "open");
    send(p, FRAMING, framing({ motion: { vx: 1, vy: 0, energy: 1 } }));
    send(p, EMOTION, emotion());
    send(p, REACTIONS, reaction(9, "rain"));
    p.advance(300);
  }];
  yield ["closed", (p) => {
    p.window.fire("pagehide", { persisted: false });
    p.window.fire("pageshow", { persisted: true });
    p.window.fire("online");
    p.show();
    p.advance(6000);
  }];
}

// Returns the first difference as text, or null.
export async function compareScene(oldHtml, newHtml, options) {
  const pages = [oldHtml, newHtml].map((html) => loadPage(html, options));
  let count = 0;
  const difference = (step) => {
    const [a, b] = pages.map((p) => p.takeCalls());
    count += a.length;
    for (let i = 0; i < Math.max(a.length, b.length); i++) {
      const [x, y] = [a[i] ?? [], b[i] ?? []];
      if (x.length !== y.length || x.some((value, k) => !Object.is(value, y[k]))) {
        return `${step}, call ${i}:\n    old ${x.join(" ")}\n    new ${y.join(" ")}`;
      }
    }
    return null;
  };
  await settle();
  let found = difference("loading");
  for (const [step, action] of scene()) {
    if (found) return { found, count };
    pages.forEach(action); // both before settle(), which lets the promises of both pages run
    await settle();
    found = difference(step);
  }
  return { found, count };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [oldDir, newDir, ...names] = process.argv.slice(2);
  if (!newDir) {
    console.error("Usage: node compare_pages.mjs <old dir> <new dir> [page...]");
    process.exit(2);
  }
  let failures = 0;
  for (const name of names.length ? names : Object.keys(QUERIES)) {
    const [a, b] = [oldDir, newDir].map((dir) => readFileSync(join(dir, `${name}.html`), "utf8"));
    let calls = 0, scenes = 0;
    for (const query of QUERIES[name]) {
      for (const dpr of [1, 2]) {
        const { found, count } = await compareScene(a, b, { query, dpr, frameIn: "all-stage" });
        calls += count;
        scenes += 1;
        if (found) {
          failures += 1;
          console.log(`DIFFERENT /${name}?${query} at devicePixelRatio ${dpr}: ${found}`);
        }
      }
    }
    console.log(`${name}: ${scenes} scenes, ${calls} calls compared`);
  }
  process.exit(failures ? 1 : 0);
}
