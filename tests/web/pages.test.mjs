// Behaviour of the overlay pages. Run with: node --test tests/web/pages.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { compareScene } from "./compare_pages.mjs";
import { ART, loadPage, readPage, settle } from "./page_harness.mjs";

const FRAMING = "/api/framing/events", EMOTION = "/api/emotion/events", REACTIONS = "/api/reactions/events";
const html = Object.fromEntries(["camera", "emotion", "mask", "reactions"].map((name) => [name, readPage(name)]));

async function open(name, query = "", options = {}) {
  const page = loadPage(html[name], { query, ...options });
  await settle(); // the art arrives
  return page;
}
const stream = (page, url) => {
  const [source, ...more] = page.openSources(url);
  assert(source && more.length === 0, `expected one connection to ${url}, have ${more.length + (source ? 1 : 0)}`);
  return source;
};
// ts is a time of the server, which says nothing about the clock of the page.
const motion = (vx, vy = 0, energy = Math.hypot(vx, vy)) => ({ ts: 5, motion: { vx, vy, energy } });
const callsTo = (calls, who, what) => calls.filter((c) => c[0] === who && c[1] === what);

// ---- Connections: the same rules on every page ----

const mood = (more) => ({ enabled: true, visible: true, emotion: "Happiness", confidence: 0.876, ...more });
const fired = (id, more) => ({ enabled: true, active: true, reaction: "thumbs_up", trigger_id: id, ...more });

// Page, options, address of its events, and a state that it reacts to at once.
const PAGES = [
  ["camera", "shape=fluid", FRAMING, { camera_enabled: false }],
  ["emotion", "", EMOTION, mood()],
  ["reactions", "", REACTIONS, fired(1)],
  ["mask", "", FRAMING, motion(1)],
  ["mask", "motion=0&reactive=1&mode=ring", EMOTION, mood()]
];
for (const [name, query, url, state] of PAGES) {
  const title = `/${name}${query && `?${query}`}`;
  // How long the page waits before it connects again after a failure.
  const retryDelay = (page) => {
    const before = page.sources.length;
    stream(page, url).fail();
    let waited = 0;
    while (page.sources.length === before && waited < 10000) {
      page.advance(100);
      waited += 100;
    }
    return waited;
  };

  test(`${title} opens one connection, to ${url}`, async () => {
    const page = await open(name, query);
    page.advance(3000);
    assert.deepEqual(page.sources.map((s) => s.url), [url]);
  });

  test(`${title} reconnects after 500 ms, doubling up to 5 s, and starts over once connected`, async () => {
    const page = await open(name, query);
    assert.deepEqual(Array.from({ length: 6 }, () => retryDelay(page)), [500, 1000, 2000, 4000, 5000, 5000]);
    stream(page, url).open();
    assert.equal(retryDelay(page), 500);
    assert.equal(retryDelay(page), 1000);
  });

  test(`${title} reconnects at once when the network is back`, async () => {
    const page = await open(name, query);
    retryDelay(page);
    retryDelay(page);
    stream(page, url).fail();
    page.window.fire("online");
    assert.equal(retryDelay(page), 500);
    const connections = page.sources.length;
    page.window.fire("online");
    assert.equal(page.sources.length, connections, "a working connection stays");
  });

  test(`${title} ignores events from a connection it has given up`, async () => {
    const page = await open(name, query);
    const lost = stream(page, url);
    lost.fail();
    lost.fail(); // must not start a second retry or lengthen the delay
    lost.open(); // must not reset the delay
    page.takeCalls();
    lost.send(state);
    page.advance(17);
    const ignored = page.takeCalls();
    const other = await open(name, query);
    stream(other, url).fail();
    other.takeCalls();
    other.advance(17);
    assert.deepEqual(ignored, other.takeCalls(), "a late state has no effect");
    page.advance(482);
    assert.equal(page.openSources().length, 0);
    page.advance(1);
    const current = stream(page, url);
    lost.fail();
    lost.open();
    page.advance(600);
    assert.equal(stream(page, url), current);
    assert.equal(retryDelay(page), 1000);
  });

  test(`${title} disconnects and stops drawing while hidden`, async () => {
    const page = await open(name, query);
    retryDelay(page);
    page.hide();
    assert.equal(page.openSources().length, 0);
    assert.equal(page.animating, false);
    page.window.fire("online");
    page.advance(20000);
    assert.equal(page.openSources().length, 0);
    assert.deepEqual(page.pendingTimers, []);
    page.show();
    stream(page, url);
    assert.equal(retryDelay(page), 500, "the retry delay starts over");
  });

  test(`${title} cancels a retry when it is hidden`, async () => {
    const page = await open(name, query);
    stream(page, url).fail();
    page.hide();
    assert.deepEqual(page.pendingTimers, []);
  });

  test(`${title} loaded in the background connects when shown`, async () => {
    const page = await open(name, query, { hidden: true });
    page.advance(3000);
    assert.equal(page.sources.length, 0);
    assert.equal(page.animating, false);
    page.show();
    stream(page, url);
  });

  test(`${title} comes back from the back/forward cache`, async () => {
    const page = await open(name, query);
    retryDelay(page);
    page.window.fire("pagehide", { persisted: true });
    assert.equal(page.openSources().length, 0);
    assert.equal(page.animating, false);
    page.window.fire("pageshow", { persisted: true });
    stream(page, url);
    assert.equal(retryDelay(page), 500);
  });

  test(`${title} stays closed once it is unloaded`, async () => {
    const page = await open(name, query);
    page.window.fire("pagehide", { persisted: false });
    const connections = page.sources.length;
    page.window.fire("pageshow", { persisted: true });
    page.window.fire("online");
    page.show();
    page.advance(6000);
    assert.equal(page.sources.length, connections);
    assert.equal(page.openSources().length, 0);
    assert.equal(page.animating, false);
    assert.deepEqual(page.pendingTimers, []);
  });

  test(`${title} does not connect on the first pageshow, which every load gets`, async () => {
    const page = await open(name, query);
    page.window.fire("pageshow", { persisted: false });
    assert.equal(page.sources.length, 1);
  });

  test(`${title} survives broken states`, async () => {
    const page = await open(name, `${query}&debug=1`);
    const source = stream(page, url);
    for (const broken of ["not json", "null", "5", "[]", "{}", '{"motion":5,"face":5,"box":5,"crop":5,"anchor":5}']) {
      source.send(broken);
      page.advance(50);
    }
    assert.equal(stream(page, url), source);
  });
}

test("pages take over a size that changed while they were hidden", async () => {
  for (const [name, query, canvas] of [["camera", "shape=flame", "fx-front"], ["mask", "", "c"], ["reactions", "", "fx"]]) {
    for (const [hide, show] of [
      [(page) => page.hide(), (page) => page.show()],
      [(page) => page.window.fire("pagehide", { persisted: true }), (page) => page.window.fire("pageshow", { persisted: true })]
    ]) {
      const page = await open(name, query);
      hide(page);
      Object.assign(page.window, { innerWidth: 1000, innerHeight: 500 });
      show(page);
      assert.deepEqual([page.get(canvas).width, page.get(canvas).height], [1000, 500], name);
    }
  }
});

test("/emotion and /reactions fetch the art again after a failure", async () => {
  for (const [name, url] of [["emotion", EMOTION], ["reactions", REACTIONS]]) {
    const page = loadPage(html[name], { reply: () => { throw new Error("no server"); } });
    await settle();
    page.reply = () => ({ ok: false });
    stream(page, url).open();
    await settle();
    assert.equal(page.fetches.length, 2, name);
    page.reply = () => ({ ok: true, json: async () => ART });
    stream(page, url).open();
    await settle();
    stream(page, url).open();
    await settle();
    assert.deepEqual(page.fetches, Array(3).fill({ url: "/emoji/art.json", method: "GET" }), name);
  }
});

// ---- /emotion ----

const visible = (page) => page.get("badge").classList.contains("visible");
const label = (page) => page.get("caption").textContent;

test("/emotion shows the badge while there is an emotion", async () => {
  const page = await open("emotion", "label=1");
  const send = (state) => stream(page, EMOTION).send(state);
  assert.equal(visible(page), false);
  assert.equal(page.animating, false);
  send(mood());
  assert(visible(page) && page.animating);
  assert.equal(label(page), "Happiness  88%");
  assert.equal(page.get("glyph").textContent, "😄");
  assert.equal(page.get("badge").styles["--color"], `#${ART.faces.Happiness.color.toString(16)}`);
  for (const off of [{ visible: false }, { enabled: false }]) {
    send(mood());
    send(mood(off));
    assert(!visible(page) && !page.animating, JSON.stringify(off));
  }
  send(mood());
  stream(page, EMOTION).fail();
  assert(!visible(page) && !page.animating, "hidden while the server is away");
});

test("/emotion copes with fields that are missing or wrong", async () => {
  const page = await open("emotion", "label=1&debug=1");
  const send = (state) => stream(page, EMOTION).send(state);
  send(mood({ emotion: 5, confidence: "x" }));
  assert.equal(label(page), "Neutral  0%");
  send('{"enabled":true,"visible":true,"emotion":"Joy","confidence":1e999,"has_va":true,"valence":1e999,"arousal":"x"}');
  assert.equal(label(page), "Joy  0%");
  assert.equal(page.get("glyph").textContent, "😐");
  assert.match(page.get("debug-bar").textContent, /V=0\.00 A=0\.00/);
  send(mood({ confidence: 7 }));
  assert.equal(label(page), "Happiness  100%");
});

test("/emotion?debug=1 tells when it is calibrating or disabled", async () => {
  const page = await open("emotion", "debug=1");
  const send = (state) => stream(page, EMOTION).send(state);
  send(mood({ calibrating: true, visible: false }));
  assert.match(page.get("debug-bar").textContent, /CALIBRATING/);
  assert.equal(visible(page), false);
  send(mood({ enabled: false }));
  assert.match(page.get("debug-bar").textContent, /disabled/);
  send(mood({ has_va: true, valence: 0.5, arousal: -0.25, seq: 3 }));
  assert.equal(page.get("debug-bar").textContent, "[seq 3] visible=true Happiness (88%) V=0.50 A=-0.25");
});

test("/emotion?track=1 follows the face", async () => {
  const boxes = { box: { valid: true, x: 0.3, y: 0.5, w: 0.2, h: 0.3 }, framed_box: { valid: true, x: 0.6, y: 0.7, w: 0.2, h: 0.5 } };
  const place = async (query, more) => {
    const page = await open("emotion", query);
    stream(page, EMOTION).send(mood({ ...boxes, ...more }));
    const { left = "", top = "" } = page.get("badge").styles;
    return `${left} ${top}`.trim();
  };
  assert.equal(await place(""), "");
  assert.equal(await place("track=1"), "41.00% 37.40%");
  assert.equal(await place("track=1&mirror=1"), "81.00% 37.40%");
  assert.equal(await place("track=1&framed=1"), "71.00% 49.00%");
  assert.equal(await place("track=1&framed=1&mirror=1"), "51.00% 49.00%");
  assert.equal(await place("track=1&framed=1", { framed_box: { valid: false } }), "41.00% 37.40%");
  assert.equal(await place("track=1", { box: { valid: false } }), "");
  for (const key of ["x", "y", "w", "h"]) {
    assert.equal(await place("track=1", { box: { ...boxes.box, [key]: null } }), "", `without ${key}`);
  }
});

test("/emotion?track=1 glides only after the badge has its first position", async () => {
  const page = await open("emotion", "track=1");
  const tracked = mood({ box: { valid: true, x: 0.3, y: 0.5, w: 0.2, h: 0.3 } });
  const glides = () => page.get("badge").classList.contains("positioned");
  stream(page, EMOTION).send(tracked);
  assert.equal(glides(), false);
  page.advance(100);
  assert.equal(glides(), true);
  stream(page, EMOTION).send(mood({ visible: false }));
  assert.equal(glides(), false);
  stream(page, EMOTION).send(tracked);
  stream(page, EMOTION).send(mood({ visible: false }));
  page.advance(100);
  assert.equal(glides(), false, "hidden before the first position was drawn");
});

test("/emotion uses the font's emoji until the art is there, and always with style=unicode", async () => {
  const usesFont = (page) => page.get("emoji-wrap").classList.contains("unicode");
  const page = loadPage(html.emotion);
  assert.equal(usesFont(page), true);
  await settle();
  assert.equal(usesFont(page), false);
  const plain = await open("emotion", "style=unicode");
  stream(plain, EMOTION).send(mood());
  assert(usesFont(plain) && visible(plain) && !plain.animating);
  assert.deepEqual(plain.fetches, []);
});

test("/emotion?debug=1 previews faces with the keys", async () => {
  const page = await open("emotion", "debug=1&label=1");
  Object.keys(ART.faces).forEach((name, i) => {
    page.key(String(i + 1));
    assert.equal(label(page), `${name}  95%`);
  });
  page.advance(4900);
  stream(page, EMOTION).send(mood());
  assert.equal(label(page), "Surprise  95%", "a preview hides live states for 5 s");
  page.advance(200);
  stream(page, EMOTION).send(mood());
  assert.equal(label(page), "Happiness  88%");
  page.key("1");
  page.key("0");
  assert.equal(visible(page), false);
  stream(page, EMOTION).send(mood());
  assert.equal(visible(page), true, "0 ends the preview");
  page.key("c");
  assert.deepEqual(page.fetches.at(-1), { url: "/api/calibrate", method: "POST" });

  const requests = page.fetches.length;
  for (const modifier of ["ctrlKey", "metaKey", "altKey"]) {
    page.key("c", { [modifier]: true });
    page.key("1", { [modifier]: true });
  }
  assert.equal(page.fetches.length, requests);
  assert.equal(label(page), "Happiness  88%");

  const normal = await open("emotion");
  normal.key("1");
  normal.key("c");
  assert(!visible(normal) && normal.fetches.length === 1, "no keys without debug=1");
});

// ---- /reactions ----

// Mean position of what the next frame draws, 0..1; null when it draws nothing.
function drawnAt(page) {
  page.takeCalls();
  page.advance(17);
  const points = callsTo(page.takeCalls(), "fx", "lineTo");
  if (points.length === 0) return null;
  const mean = (i) => points.reduce((sum, p) => sum + p[i], 0) / points.length;
  const units = page.get("fx").height / 100;
  return { x: (mean(2) * units) / page.get("fx").width, y: mean(3) / 100 };
}
function assertNear(at, x, y, message) {
  assert(at && Math.abs(at.x - x) < 0.06 && Math.abs(at.y - y) < 0.06, `${message ?? "drawn"} at ${JSON.stringify(at)}, not ${x}, ${y}`);
}

test("/reactions plays each trigger once and is idle afterwards", async () => {
  const page = await open("reactions");
  const send = (state) => stream(page, REACTIONS).send(state);
  send(fired(4, { active: false, reaction: "none" }));
  assert.equal(page.animating, false);
  send(fired(5));
  assert.equal(page.animating, true);
  for (let i = 0; i < 40; i++) {
    page.advance(100);
    send(fired(5));
  }
  assert.equal(page.animating, false);
  send(fired(6));
  assert.equal(page.animating, true);
});

test("/reactions plays what is active when it connects, also after a server restart", async () => {
  const page = await open("reactions");
  stream(page, REACTIONS).send(fired(40));
  assert.equal(page.animating, true);
  page.advance(4000);
  stream(page, REACTIONS).fail();
  page.advance(500);
  stream(page, REACTIONS).send(fired(40));
  assert.equal(page.animating, false, "already played");
  stream(page, REACTIONS).send(fired(1, { active: false }));
  assert.equal(page.animating, false);
  stream(page, REACTIONS).send(fired(2));
  assert.equal(page.animating, true, "the server counts from 0 again");
});

test("/reactions ignores states that are no trigger", async () => {
  const page = await open("reactions");
  const send = (state) => stream(page, REACTIONS).send(state);
  send(fired(1, { active: false }));
  let id = 1;
  for (const more of [{ enabled: false }, { active: false }, { reaction: "none" }, { reaction: "toString" }, { reaction: "" }]) {
    send(fired(++id, more));
    assert.equal(page.animating, false, JSON.stringify(more));
  }
  for (const trigger of ['"9"', "null", "1e999"]) {
    send(`{"enabled":true,"active":true,"reaction":"rain","trigger_id":${trigger}}`);
    assert.equal(page.animating, false, `trigger_id ${trigger}`);
  }
  send(fired(++id));
  assert.equal(page.animating, true);
});

test("/reactions draws at the hand", async () => {
  const anchors = { anchor: { x: 0.2, y: 0.7 }, framed_anchor: { x: 0.7, y: 0.4 } };
  const place = async (query, more) => {
    const page = await open("reactions", query);
    stream(page, REACTIONS).send(fired(1, { ...anchors, ...more }));
    page.advance(1000);
    return drawnAt(page);
  };
  assertNear(await place(""), 0.2, 0.7, "anchor");
  assertNear(await place("mirror=1"), 0.8, 0.7, "mirrored anchor");
  assertNear(await place("framed=1"), 0.7, 0.4, "framed anchor");
  assertNear(await place("framed=1&mirror=1"), 0.3, 0.4, "mirrored framed anchor");
  assertNear(await place("framed=1", { framed_anchor: null }), 0.2, 0.7, "fallback to anchor");
  for (const anchor of [null, {}, { x: "a", y: 0.7 }, { x: 0.2, y: null }]) {
    assertNear(await place("", { anchor }), 0.5, 0.5, JSON.stringify(anchor));
  }
});

test("/reactions keeps the three newest reactions, and none after it was hidden", async () => {
  const page = await open("reactions");
  [0.1, 0.3, 0.5, 0.7, 0.9].forEach((x, i) => stream(page, REACTIONS).send(fired(i, { anchor: { x, y: 0.5 } })));
  page.advance(1000);
  assertNear(drawnAt(page), 0.7, 0.5, "mean of the last three");
  page.takeCalls();
  page.hide();
  assert.equal(callsTo(page.takeCalls(), "fx", "clearRect").length, 1);
  page.show();
  assert.equal(page.animating, false);
});

test("/reactions starts once the art has arrived", async () => {
  const page = loadPage(html.reactions);
  stream(page, REACTIONS).send(fired(1));
  assert.equal(page.animating, false);
  await settle();
  assert.equal(page.animating, true);
});

test("/reactions?debug=1 shows the state and previews with the keys", async () => {
  const page = await open("reactions", "debug=1");
  const send = (state) => stream(page, REACTIONS).send(state);
  send(fired(1, { active: false, hands: 2, poses: ["fist", "peace"], candidate: "balloons", progress: 0.42 }));
  assert.match(page.get("debug-txt").textContent, /hands=2 \[fist, peace\] \| candidate=balloons/);
  assert.equal(page.get("hold-bar").style.width, "42%");
  send(fired(1, { active: false, progress: 7 }));
  assert.equal(page.get("hold-bar").style.width, "100%");
  send(fired(1, { active: false, progress: "x" }));
  assert.equal(page.get("hold-bar").style.width, "0%");
  send({ enabled: false });
  assert.match(page.get("debug-txt").textContent, /disabled/);
  for (const modifier of ["ctrlKey", "metaKey", "altKey"]) page.key("1", { [modifier]: true });
  page.key("9");
  assert.equal(page.animating, false);
  for (const key of "12345678") {
    page.key(key);
    assert.equal(page.animating, true, `key ${key}`);
    page.advance(6000, 200);
    assert.equal(page.animating, false, `key ${key} ends`);
  }
  const normal = await open("reactions");
  normal.key("1");
  assert.equal(normal.animating, false, "no keys without debug=1");
});

// ---- Masks: /camera clips the video, /mask draws on a canvas ----

// The contour of the last frame in pixels, clockwise from the right.
const contours = {
  camera(page) {
    const text = page.get("stage").style.clipPath;
    return [...text.matchAll(/([\d.-]+)% ([\d.-]+)%/g)].map(([, x, y]) => [x * page.window.innerWidth / 100, y * page.window.innerHeight / 100]);
  },
  mask(page) {
    page.takeCalls();
    page.advance(17);
    const calls = page.takeCalls();
    const start = calls.findLastIndex((c, i) => c[1] === "moveTo" && calls[i + 100]?.[1] === "lineTo");
    const end = calls.findIndex((c, i) => i > start && c[1] === "closePath");
    return calls.slice(start, end).map((c) => [c[2], c[3]]);
  }
};
// How far the middle of the contour is from the middle of the picture, in pixels.
function offCenter(page, name) {
  const points = contours[name](page);
  assert(points.length > 100, `${points.length} contour points`);
  const mean = (i) => points.reduce((sum, p) => sum + p[i], 0) / points.length;
  return { x: mean(0) - page.window.innerWidth / 2, y: mean(1) - page.window.innerHeight / 2 };
}
// wobble=0 leaves an exact circle while nothing moves.
const FLUID = { camera: "shape=fluid&wobble=0", mask: "style=fluid&mode=mask&wobble=0" };

for (const name of ["camera", "mask"]) {
  const moving = async (query, states, wait = 300) => {
    const page = await open(name, `${FLUID[name]}&${query}`);
    for (const state of states) {
      stream(page, FRAMING).send(state);
      page.advance(wait);
    }
    return page;
  };
  const RIGHT = [motion(1)];

  test(`/${name} lets the mask lag behind the movement`, async () => {
    const still = offCenter(await moving("", [motion(0)]), name);
    assert(Math.hypot(still.x, still.y) < 0.1);
    const x = async (query, states = RIGHT) => offCenter(await moving(query, states), name).x;
    const right = await x("");
    assert(right < -2, `moved by ${right}`);
    const near = (actual, expected) => assert(Math.abs(actual - expected) < 0.2, `${actual}, not ${expected}`);
    near(await x("mirror=1"), -right);
    near(await x("motionGain=0"), 0);
    near(await x("", [motion(50, 0, 1)]), await x("", [motion(1.5, 0, 1)])); // clamped
    near(await x("motionGain=3&speed=1", [motion(0.5)]), await x("", [motion(1.5, 0, 1.2)]));
    near(await x("", ['{"motion":{"energy":0.5,"vx":"a","vy":1e999}}']), 0);
    near(await x("", ['{"motion":{"energy":1e999,"vx":1}}']), 0);
    assert(offCenter(await moving("", [motion(0, 1)]), name).y < -2);
  });

  test(`/${name} keeps the last movement for 450 ms, then lets it fade`, async () => {
    const page = await moving("", RIGHT, 440);
    const held = offCenter(page, name).x;
    page.advance(3000);
    assert(held < -2 && Math.abs(offCenter(page, name).x) < 0.3, "it returned to the middle");
  });

  test(`/${name} stops moving at once when the server says so or goes away`, async () => {
    for (const stop of [(s) => s.send({}), (s) => s.fail()]) {
      const page = await moving("", RIGHT, 100);
      stop(stream(page, FRAMING));
      page.advance(1400);
      assert(Math.abs(offCenter(page, name).x) < 0.3);
    }
  });

  test(`/${name} derives the movement from the face position when there is no motion`, async () => {
    const face = (x, y = 0.5) => ({ face: { valid: true, x, y, w: 0.2, h: 0.3 } });
    const x = async (query, states, wait) => offCenter(await moving(query, states, wait), name).x;
    const steps = [0.3, 0.4, 0.5, 0.6].map((v) => face(v));
    const right = await x("", steps, 100);
    assert(right < -0.5, `moved by ${right}`);
    assert(Math.abs(await x("mirror=1", steps, 100) + right) < 0.2);
    assert.equal(await x("", steps.map((state) => ({ ts: 5, ...state })), 100), right, "whatever the server's clock says");
    assert(Math.abs(await x("", [face(0.5)], 100)) < 0.1, "one position is no movement");
    assert(Math.abs(await x("", [face(0.2), face(0.8)], 1200)) < 0.1, "the old position is too old");
    for (const broken of [{ face: { valid: true, x: null, y: 0.5 } }, { face: { valid: false, x: 0.6, y: 0.5 } }]) {
      assert(Math.abs(await x("", [face(0.2), broken, face(0.8)], 100)) < 0.1, "starts over after a broken state");
    }
  });

  test(`/${name} forgets the movement while hidden`, async () => {
    for (const pause of [(page) => { page.hide(); page.show(); }, (page) => {
      page.window.fire("pagehide", { persisted: true });
      page.window.fire("pageshow", { persisted: true });
    }]) {
      const page = await moving("", RIGHT);
      pause(page);
      page.advance(17);
      assert(Math.abs(offCenter(page, name).x) < 0.1);
    }
  });

  test(`/${name} swaps left and right with m`, async () => {
    const page = await moving("", [motion(1), motion(1)], 200);
    page.key("m", { ctrlKey: true });
    assert(offCenter(page, name).x < -2);
    page.key("m");
    page.advance(400);
    assert(offCenter(page, name).x > 1, "also the movement so far");
    stream(page, FRAMING).send(motion(1));
    page.advance(300);
    assert(offCenter(page, name).x > 2);
  });

  test(`/${name} draws a contour without a seam`, async () => {
    for (const shape of ["fluid", "flame", "fireball"]) {
      const page = await open(name, name === "camera" ? `shape=${shape}` : `style=${shape}&mode=mask`);
      stream(page, FRAMING).send(motion(0.6, 0.6));
      for (let i = 0; i < 12; i++) {
        page.advance(90);
        // How far each radius is from the line through the two before it.
        const middle = [page.window.innerWidth / 2, page.window.innerHeight * (shape === "flame" ? 0.54 : 0.5)];
        const radii = contours[name](page).map(([x, y]) => Math.hypot(x - middle[0], y - middle[1]));
        const at = (k) => radii[(k + radii.length) % radii.length];
        const bend = (k) => Math.abs(at(k) - 2 * at(k - 1) + at(k - 2));
        const around = Math.max(...[-5, -4, -3, -2, -1, 2, 3, 4, 5].map(bend));
        assert(bend(0) < 2 * around + 0.3 && bend(1) < 2 * around + 0.3, `${shape}: ${bend(0)} and ${bend(1)} px, next to ${around} px`);
      }
    }
  });
}

// Colors that belong to one palette each: the glow of the rim.
const GLOW = { fire: "255,72,16", blue: "56,189,248", plasma: "192,92,255" };
const OUTLINED = { camera: ["shape", "fx-front", "&border=1"], mask: ["style", "canvas-1", "&mode=ring"] };
for (const [name, [option, layer, border]] of Object.entries(OUTLINED)) {
  const glow = (page) => {
    page.takeCalls();
    page.advance(17);
    const colors = callsTo(page.takeCalls(), layer, "strokeStyle").map((c) => c[3]).join(" ");
    return Object.keys(GLOW).filter((key) => colors.includes(`(${GLOW[key]},`)).join();
  };

  test(`/${name} chooses the palette by name, or by shape when there is no such palette`, async () => {
    for (const [query, expected] of [["fluid", "blue"], ["flame", "fire"], ["fireball", "fire"], ["fluid&palette=fire", "fire"],
                                     ["flame&palette=%20Plasma%20", "plasma"], ["fluid&palette=nope", "blue"], ["flame&palette=nope", "fire"]]) {
      assert.equal(glow(await open(name, `${option}=${query}${border}`)), expected, query);
    }
    const page = await open(name, `${option}=flame${border}`);
    page.key("p", { metaKey: true });
    assert.equal(glow(page), "fire");
    page.key("p");
    assert.equal(glow(page), "blue");
  });

  test(`/${name} clears its canvases when it is hidden and never uses slow canvas shadows`, async () => {
    const page = await open(name, `${option}=fireball${border}`);
    stream(page, FRAMING).send(motion(1));
    page.advance(500);
    const drawn = page.takeCalls();
    assert(callsTo(drawn, layer, "drawImage").length > 0, "sparks");
    assert.deepEqual(drawn.filter((c) => c[1] === "shadowColor" || (c[1] === "shadowBlur" && c[3] !== 0)), []);
    if (name === "mask") {
      const fire = await open(name, "style=fireball&mode=fire");
      fire.advance(500);
      assert(fire.takeCalls().every((c) => c[1] !== "shadowBlur" || c[3] === 0));
    }
    page.hide();
    assert.equal(callsTo(page.takeCalls(), layer, "clearRect").length, 1);
    page.show();
    page.advance(17);
    const sparks = () => callsTo(page.takeCalls(), layer, "drawImage").length;
    assert(sparks() < 5, "sparks left from before");
    page.advance(1000);
    page.window.fire("pagehide", { persisted: true });
    page.takeCalls();
    page.window.fire("pageshow", { persisted: true });
    page.advance(17);
    assert(sparks() < 5, "sparks left from before");
  });
}

// ---- /camera ----

const video = (page) => page.get("cam").getAttribute("src");

test("/camera restarts a broken video after 500 ms, doubling up to 3 s", async () => {
  const page = await open("camera");
  const cam = page.get("cam");
  const retryDelay = (event) => {
    const before = video(page);
    cam[event]();
    cam[event](); // a second event must not start another retry
    let waited = 0;
    while (video(page) === before && waited < 10000) {
      page.advance(100);
      waited += 100;
    }
    return waited;
  };
  assert.match(video(page), /^\/video\?t=/);
  assert.deepEqual(["onerror", "onabort", "onerror", "onerror", "onerror"].map(retryDelay), [500, 1000, 2000, 3000, 3000]);
  cam.onload();
  assert.equal(retryDelay("onerror"), 500);
  assert.equal(cam.onstalled, undefined, "a stalled video is not an error");

  retryDelay("onerror");
  page.hide();
  page.show();
  assert.equal(retryDelay("onerror"), 500);
  retryDelay("onerror");
  page.window.fire("pagehide", { persisted: true });
  assert.equal(video(page), null);
  page.window.fire("pageshow", { persisted: true });
  assert.equal(retryDelay("onerror"), 500);

  const stale = cam.onerror;
  page.hide();
  assert.equal(video(page), null);
  page.show();
  const current = video(page);
  stale();
  page.advance(5000);
  assert.equal(video(page), current, "an old video must not restart the new one");
});

test("/camera ignores an error of a video that it has replaced", async () => {
  const page = await open("camera");
  const cam = page.get("cam");
  const stale = cam.onerror;
  page.window.fire("online");
  const second = video(page);
  stale();
  page.advance(100);
  cam.onerror();
  page.advance(500);
  assert.notEqual(video(page), second, "the error of the new video still counts");
});

test("/camera restarts the video when the server comes back", async () => {
  const page = await open("camera");
  const first = video(page);
  stream(page, FRAMING).open();
  assert.equal(video(page), first);
  stream(page, FRAMING).fail();
  page.advance(500);
  stream(page, FRAMING).open();
  const second = video(page);
  assert.notEqual(second, first);
  stream(page, FRAMING).open();
  assert.equal(video(page), second);

  stream(page, FRAMING).fail();
  page.window.fire("online");
  const third = video(page);
  assert.notEqual(third, second);
  stream(page, FRAMING).open();
  assert.equal(video(page), third, "online has restarted it already");
});

test("/camera shows no video while the camera is disabled", async () => {
  const page = await open("camera");
  stream(page, FRAMING).send({ camera_enabled: false });
  assert.equal(video(page), null);
  page.window.fire("online");
  page.advance(10000);
  assert.equal(video(page), null);
  page.hide();
  page.show();
  assert.equal(video(page), null);
  stream(page, FRAMING).open();
  stream(page, FRAMING).send({ camera_enabled: true });
  assert.match(video(page), /^\/video/);
});

test("/camera without a moving mask reads only the first state of each connection", async () => {
  for (const [query, reads] of [["", false], ["shape=fluid&motion=0", false], ["shape=fluid", true], ["debug=1", true]]) {
    const page = await open("camera", query);
    stream(page, FRAMING).send({ camera_enabled: true });
    stream(page, FRAMING).send({ camera_enabled: false });
    assert.equal(video(page) === null, reads, query);
    stream(page, FRAMING).open();
    stream(page, FRAMING).send({ camera_enabled: false });
    assert.equal(video(page), null, query);
  }
});

test("/camera applies shapes and corner radii", async () => {
  const styles = async (query) => {
    const page = await open("camera", query);
    page.advance(50);
    return {
      page,
      circle: page.get("stage").classList.contains("shape-circle"),
      radius: page.get("stage").style.borderRadius,
      clipped: page.get("stage").style.clipPath !== "",
      border: page.get("fx-front").style.display
    };
  };
  for (const [query, expected] of [
    ["", [false, "", false, "none"]], ["shape=star", [false, "", false, "none"]], ["shape=circle&radius=9", [true, "", false, "none"]],
    ["shape=rounded", [false, "24px", false, "none"]], ["shape=ROUNDED&radius=50", [false, "50px", false, "none"]],
    ["shape=rounded&radius=9999", [false, "4096px", false, "none"]], ["shape=rounded&radius=12px", [false, "24px", false, "none"]],
    ["radius=30", [false, "30px", false, "none"]], ["radius=x", [false, "", false, "none"]],
    ["shape=fluid", [false, "", true, "none"]], ["shape=fluid&border=1", [false, "", true, "block"]],
    ["shape=flame", [false, "", true, "block"]], ["shape=fireball&border=0", [false, "", true, "none"]]
  ]) {
    const { circle, radius, clipped, border } = await styles(query);
    assert.deepEqual([circle, radius, clipped, border], expected, query);
  }
  const { page } = await styles("shape=fluid");
  const front = page.get("fx-front");
  assert.deepEqual([front.width, front.height], [0, 0], "no canvas memory without a border");
  assert.equal(page.takeCalls().some((c) => c[0].startsWith("fx-") && c[1] === "lineTo"), false);
});

test("/camera limits the size of the mask", async () => {
  const radius = async (query) => {
    const page = await open("camera", `shape=fluid&wobble=0&${query}`);
    page.advance(50);
    return Math.round((contours.camera(page)[0][0] - 320) / 3.6) / 100;
  };
  assert.equal(await radius(""), 0.45);
  assert.equal(await radius("border=1"), 0.42);
  assert.equal(await radius("blobRadius=0.3"), 0.3);
  assert.equal(await radius("blobRadius=0"), 0.2);
  assert.equal(await radius("blobRadius=9"), 0.49);
  assert.equal(await radius("blobRadius=0.3em"), 0.45);
});

test("/camera has keys for shape, mirror and recentering", async () => {
  const page = await open("camera");
  page.key("s", { altKey: true });
  page.key("r", { ctrlKey: true });
  assert(!page.get("stage").classList.contains("shape-circle") && page.fetches.length === 0);
  page.key("r");
  assert.deepEqual(page.fetches, [{ url: "/api/framing/reset", method: "POST" }]);
  page.key("m");
  assert.equal(page.get("cam").classList.contains("mirror"), true);
  const seen = [];
  for (let i = 0; i < 6; i++) {
    page.key("s");
    page.advance(50);
    const stage = page.get("stage");
    seen.push(stage.classList.contains("shape-circle") ? "circle" : stage.style.borderRadius || (stage.style.clipPath ? "mask" : "plain"));
  }
  assert.deepEqual(seen, ["circle", "24px", "mask", "mask", "mask", "plain"]);
  assert.equal(page.animating, false);
});

test("/camera?debug=1 describes the framing", async () => {
  const page = await open("camera", "debug=1&mirror=1");
  Object.assign(page.get("cam"), { naturalWidth: 720, naturalHeight: 405 });
  const send = (state) => stream(page, FRAMING).send(state);
  const box = { x: 0.1, y: 0.2, w: 0.5, h: 0.5 };
  const boxes = () => callsTo(page.takeCalls(), "minimap", "strokeRect").slice(1).map((c) => c.slice(2, 4).map(Math.round));
  page.takeCalls();
  send({ auto_frame: true, tracking: true, zoom: 1.5, crop: box, face: { valid: true, x: 0.25, y: 0.5, w: 0.2, h: 0.2 }, ...motion(0.5) });
  assert.match(page.get("debug-hud").textContent, /^FRAME: TRACKING \| zoom=1\.50x \| out=720x405 \| shape=rect \| motion=0\.50\n/);
  assert.deepEqual(boxes(), [[114, 40], [71, 21]], "face and crop, mirrored");
  send('{"auto_frame":true,"holding":true,"zoom":1e999,"motion":{"energy":"x"},"crop":{"x":0,"y":0,"w":null,"h":1},"face":{"valid":true,"x":0,"y":0,"w":1}}');
  assert.match(page.get("debug-hud").textContent, /HOLD \| zoom=1\.00x .* motion=0\.00\n/);
  assert.deepEqual(boxes(), []);
  for (const field of ["x", "y", "w", "h"]) {
    const broken = JSON.stringify({ ...box, valid: true, [field]: "huge" }).replace('"huge"', "1e999");
    send(`{"face":${broken},"crop":${broken}}`);
    assert.deepEqual(boxes(), [], field);
  }
  send({ camera_enabled: false });
  assert.match(page.get("debug-hud").textContent, /disabled/);
  assert.equal(page.takeCalls().filter((c) => c[0] === "minimap").at(-1)[1], "clearRect");
});

test("/camera gives /all the shape of the picture", async () => {
  const ratio = (page) => page.window.frameElement.parentElement.styles["--ratio"];
  const load = (page, width, height) => {
    Object.assign(page.get("cam"), { naturalWidth: width, naturalHeight: height });
    page.get("cam").onload();
  };
  const page = await open("camera", "mirror=1", { frameIn: "all-stage" });
  load(page, 0, 0);
  assert.equal(ratio(page), undefined);
  load(page, 720, 960);
  assert.equal(ratio(page), "0.75");
  load(page, 1280, 640);
  assert.equal(ratio(page), "2");

  const other = await open("camera", "", { frameIn: "somebody-elses-page" });
  load(other, 720, 960);
  assert.equal(ratio(other), undefined);

  const alone = await open("camera");
  load(alone, 720, 960);
  Object.defineProperty(alone.window, "frameElement", { get() { throw new Error("SecurityError"); } });
  load(alone, 720, 960); // embedded in a page of another origin
});

// ---- /mask ----

test("/mask listens only to what it needs", async () => {
  const urls = async (query, options) => (await open("mask", query, options)).sources.map((s) => s.url);
  assert.deepEqual(await urls("reactive=1"), [FRAMING, EMOTION]);
  assert.deepEqual(await urls("motion=0"), []);
  assert.deepEqual(await urls("motion=0&reactive=1"), [EMOTION]);
  assert.deepEqual(await urls("reactive=1", { protocol: "file:" }), []);
});

test("/mask?reactive=1 reconnects its two streams separately", async () => {
  const page = await open("mask", "reactive=1");
  const framing = stream(page, FRAMING);
  stream(page, EMOTION).fail();
  page.advance(500);
  stream(page, EMOTION).fail();
  page.advance(999);
  assert.equal(page.openSources(EMOTION).length, 0);
  page.advance(1);
  stream(page, EMOTION);
  assert.equal(stream(page, FRAMING), framing);
  stream(page, EMOTION).fail();
  page.window.fire("online");
  stream(page, EMOTION);
  assert.equal(stream(page, FRAMING), framing);
});

test("/mask?reactive=1 glows more while there is an emotion", async () => {
  const page = await open("mask", "reactive=1&mode=ring");
  const rim = () => {
    page.advance(3000);
    page.takeCalls();
    page.advance(17);
    return callsTo(page.takeCalls(), "canvas-1", "lineWidth")[0][3];
  };
  const calm = rim();
  const send = (state) => stream(page, EMOTION).send(state);
  send(mood({ confidence: 1 }));
  const full = rim();
  assert(full > calm * 1.15, `${full} against ${calm}`);
  send(mood({ confidence: null }));
  const unknown = rim();
  assert(unknown > calm * 1.1 && unknown < full, "a missing confidence counts as 0.7");
  for (const off of [mood({ visible: false }), mood({ enabled: false }), "null"]) {
    send(mood({ confidence: 1 }));
    page.advance(1000);
    send(off);
    assert(Math.abs(rim() - calm) < 0.01, JSON.stringify(off));
  }
  send(mood({ confidence: 1 }));
  page.advance(1000);
  const width = () => {
    page.takeCalls();
    page.advance(17);
    return callsTo(page.takeCalls(), "canvas-1", "lineWidth")[0][3];
  };
  const before = width();
  stream(page, EMOTION).fail();
  page.advance(400);
  assert(width() < before * 0.95, "it fades as soon as the server is away");
});

test("/mask modes: white mask, hollow ring and full fire", async () => {
  const frame = async (query, state) => {
    const page = await open("mask", query);
    if (state) stream(page, FRAMING).send(state);
    page.advance(400);
    page.takeCalls();
    page.advance(17);
    return page.takeCalls();
  };
  const kind = async (query) => {
    const calls = await frame(query);
    if (calls.some((c) => c[1] === "globalCompositeOperation" && c[3] === "destination-out")) return "ring";
    return callsTo(calls, "c", "fillStyle").some((c) => c[3] === "#ffffff") ? "mask" : "fire";
  };
  for (const [query, expected] of [["", "mask"], ["style=nope", "mask"], ["style=flame", "fire"], ["style=fireball&mode=nope", "fire"],
                                   ["mode=ring", "ring"], ["mode=BORDER", "ring"], ["mode=frame", "ring"], ["mode=overlay", "ring"],
                                   ["mode=fire", "fire"], ["mode=full", "fire"], ["mode=solid", "fire"], ["style=flame&mode=mask", "mask"]]) {
    assert.equal(await kind(query), expected, query);
  }
  for (const [query, layer] of [["mode=mask", "c"], ["mode=mask&feather=8", "canvas-1"]]) {
    const drops = async (state) => callsTo(await frame(query, state), layer, "arc").length;
    assert.equal(await drops(), 0, "a calm fluid mask has no drops");
    assert(await drops(motion(1)) > 0);
  }
});

test("/mask?feather blurs only the white mask, once per frame", async () => {
  const blur = async (query) => {
    const page = await open("mask", query, { dpr: 2 });
    page.takeCalls();
    page.advance(17);
    return callsTo(page.takeCalls(), "c", "filter").map((c) => c[3]);
  };
  assert.deepEqual(await blur("feather=8"), ["blur(16px)"]);
  assert.deepEqual(await blur("feather=999"), ["blur(80px)"]);
  assert.deepEqual(await blur("feather=-1"), []);
  assert.deepEqual(await blur("feather=8px"), []);
  assert.deepEqual(await blur("feather=8&mode=ring"), []);

  const layerWidth = async (query) => callsTo((await open("mask", query)).takeCalls(), "canvas-1", "width").at(-1)[3];
  assert.equal(await layerWidth("feather=8"), 640);
  assert.equal(await layerWidth("mode=ring"), 640);
  assert.equal(await layerWidth(""), 0, "no memory for an unused layer");
});

test("/mask limits the size of the mask, by style", async () => {
  const radius = async (query) => {
    const page = await open("mask", `mode=mask&wobble=0&${query}`);
    return Math.round((contours.mask(page)[0][0] - 320) / 3.6) / 100;
  };
  assert.equal(await radius(""), 0.42);
  assert.equal(await radius("radius=0.3"), 0.3);
  assert.equal(await radius("radius=0"), 0.15);
  assert.equal(await radius("radius=5"), 0.49);
  assert.equal(await radius("radius=0.3x"), 0.42);
});

test("/mask has keys for style and mode", async () => {
  const page = await open("mask", "debug=1");
  const state = () => {
    page.advance(17);
    return /style=(\w+) \| mode=(\w+)/.exec(page.get("hud").textContent).slice(1).join(" ");
  };
  assert.equal(state(), "fluid mask");
  page.key("2", { ctrlKey: true });
  assert.equal(state(), "fluid mask");
  for (const [key, expected] of [["2", "flame mask"], ["v", "flame ring"], ["3", "fireball ring"], ["V", "fireball fire"], ["1", "fluid fire"], ["v", "fluid mask"]]) {
    page.key(key);
    assert.equal(state(), expected);
  }
  page.advance(3000);
  page.takeCalls();
  page.advance(1000);
  assert.equal(callsTo(page.takeCalls(), "hud", "text").length, 0, "the text is written only when it changes");
});

test("/mask?preview=1 follows the pointer instead of the camera", async () => {
  const leave = {
    "the pointer leaves the page": (page) => page.document.documentElement.fire("pointerleave"),
    "the mouse leaves the document": (page) => page.document.fire("mouseleave"),
    "the window loses the focus": (page) => page.window.fire("blur"),
    "the pointer rests": (page) => page.advance(650)
  };
  const drag = (page) => {
    for (let i = 0; i < 10; i++) {
      page.window.fire("pointermove", { clientX: 100 + 30 * i, clientY: 180 });
      page.advance(33);
      stream(page, FRAMING).send(motion(-1));
    }
  };
  for (const [name, action] of Object.entries(leave)) {
    const page = await open("mask", `${FLUID.mask}&preview=1`);
    drag(page);
    const dragged = offCenter(page, "mask").x;
    assert(dragged < -2, `dragged by ${dragged}`);
    for (let i = 0; i < 6; i++) {
      stream(page, FRAMING).send(motion(-1));
      page.advance(80);
    }
    assert(offCenter(page, "mask").x < 0, "the camera does not count yet");
    action(page);
    stream(page, FRAMING).send(motion(-1));
    page.advance(440);
    assert(offCenter(page, "mask").x > 2, `the camera counts again after ${name}`);
  }
  const rest = async (before) => {
    const page = await open("mask", `${FLUID.mask}&preview=1`);
    before(page);
    drag(page);
    page.advance(550);
    return offCenter(page, "mask").x;
  };
  const afterCamera = await rest((page) => stream(page, FRAMING).send(motion(0)));
  assert(Math.abs(afterCamera - await rest(() => {})) < 0.01, "an old camera state does not end the movement");

  const alone = await open("mask", `${FLUID.mask}&preview=1&motion=0`);
  for (let i = 0; i < 10; i++) {
    alone.window.fire("pointermove", { clientX: 100 + 30 * i, clientY: 180 });
    alone.advance(33);
  }
  alone.document.fire("mouseleave");
  alone.advance(1500);
  assert(Math.abs(offCenter(alone, "mask").x) < 0.3, "the movement ends with the pointer");

  const page = await open("mask", FLUID.mask);
  page.window.fire("pointermove", { clientX: 0, clientY: 0 });
  page.window.fire("pointermove", { clientX: 600, clientY: 0 });
  page.advance(300);
  assert(Math.abs(offCenter(page, "mask").x) < 0.1, "only with preview=1 or debug=1");
});

// ---- The comparison used for refactoring ----

test("compare_pages finds a changed constant, and nothing in equal pages", async () => {
  const options = { query: "shape=fluid" };
  const changed = html.camera.replace(") * 0.22;", ") * 0.24;");
  assert.notEqual(changed, html.camera);
  assert.equal((await compareScene(html.camera, html.camera, options)).found, null);
  assert.match((await compareScene(html.camera, changed, options)).found, /^strong movement 0, call \d+:\n +old stage style clipPath/);
});
