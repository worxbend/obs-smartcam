// Runs the script of an overlay page without a browser: a fake clock, DOM, canvas, EventSource and
// fetch. It knows nothing about layout or pixels; it records what the page does.
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const FRAME_MS = 1000 / 60;
const START_MS = 1000; // performance.now() of a page that has just loaded

// The complete pages by name, as they are built into the app: { camera: "<!doctype html>...", ... }
export function readPages(names) {
  const dir = mkdtempSync(join(tmpdir(), "smartcam-pages-"));
  try {
    const script = fileURLToPath(new URL("../../cmake/embed_web.cmake", import.meta.url));
    execFileSync("cmake", [`-DPAGES_DIR=${dir}`, "-P", script]);
    return Object.fromEntries(names.map((name) => [name, readFileSync(join(dir, `${name}.html`), "utf8")]));
  } finally {
    rmSync(dir, { recursive: true });
  }
}

// Same structure as /emoji/art.json, with simple outlines and one color per face.
function makeArt() {
  const circle = (r, cx = 0, cy = 0) => Array.from({ length: 48 }, (_, i) => {
    const a = (Math.PI * 2 * (i >> 1)) / 24;
    return i % 2 ? cy + r * Math.sin(a) : cx + r * Math.cos(a);
  });
  const pose = (parts, more) => ({ bounce: 1, shake: 0, tilt: 2, talk: 0.1, eyes: 1, parts, ...more });
  const parts = [0, 0, [5, 0xffffff], [6, 0xffffff], [7, 0x222222], [8, 0x222222], 0, 0, [9, 0x333333], 0, 0, 0, 0, 0];
  const other = Object.assign([...parts], { 6: [10, 0x884422], 8: [10, 0x552211] });
  const names = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"];
  return {
    outlines: [circle(50), circle(50), circle(48), circle(40), circle(30), circle(9, 32, 40), circle(9, 68, 40),
               circle(4, 32, 40), circle(4, 68, 40), circle(12, 50, 70), circle(14, 50, 68)],
    faces: Object.fromEntries(names.map((name, i) => [name, {
      color: 0x100000 * (i + 1) + 0x20,
      glance: 3,
      poses: [pose(parts), pose(other, { shake: 1, tilt: -3 })],
      emitters: [[3, 0x55aaff, 30, 50, 0, 30, 1200, 300, 10, -1], [2, 0xff0000, 70, 20, 5, -20, 900, 0, 12, 1]]
    }]))
  };
}
export const ART = makeArt();

// Repeatable Math.random() (mulberry32).
function seededRandom(seed) {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Target {
  #listeners = [];
  addEventListener(type, listener) { this.#listeners.push([type, listener]); }
  fire(type, event = {}) {
    for (const [t, listener] of [...this.#listeners]) if (t === type) listener.call(this, { type, ...event });
  }
}

// Lets the fetch() promises of all pages and their handlers run.
export const settle = () => new Promise((resolve) => { setImmediate(resolve); });

// frameIn: id of the element that holds the page's iframe, for a page embedded in another one.
export function loadPage(html, { query = "", protocol = "http:", width = 640, height = 360, dpr = 1, seed = 1,
                                 hidden = false, frameIn = "", art = ART, reply = null } = {}) {
  let now = START_MS;
  let lastFrame = START_MS;
  let nextId = 1;
  let calls = []; // what the page did since takeCalls(): [who, what, ...values]
  const timers = new Map();
  let frames = new Map();
  const sources = [];
  const fetches = [];
  const record = (...call) => { calls.push(call); };

  const named = (value) => (value && value.harnessName) || value;

  function makeContext(canvas) {
    const state = { canvas };
    const gradient = (kind) => (...args) => {
      const g = { harnessName: `${kind}(${args})` };
      g.addColorStop = (at, color) => { g.harnessName += ` ${at}:${color}`; };
      return g;
    };
    return new Proxy(state, {
      get(_, key) {
        if (key === "createLinearGradient" || key === "createRadialGradient") return gradient(key);
        if (key in state) return state[key];
        return (...args) => record(canvas.harnessName, key, ...args.map(named));
      },
      set(_, key, value) {
        state[key] = value;
        record(canvas.harnessName, key, "=", named(value));
        return true;
      }
    });
  }

  const unnamed = {}; // how many elements without an id, by tag
  class Element extends Target {
    constructor(tag, attributes = {}) {
      super();
      this.harnessName = attributes.id || `${tag}-${unnamed[tag] = (unnamed[tag] ?? 0) + 1}`;
      this.id = attributes.id || "";
      this.attributes = { ...attributes };
      this.classes = new Set((attributes.class || "").split(" ").filter(Boolean));
      const name = this.harnessName, classes = this.classes;
      const setClass = (c, on) => {
        if (classes.has(c) === on) return;
        if (on) classes.add(c); else classes.delete(c);
        record(name, "class", c, on);
      };
      this.classList = {
        add: (...list) => list.forEach((c) => setClass(c, true)),
        remove: (...list) => list.forEach((c) => setClass(c, false)),
        toggle: (c, on = !classes.has(c)) => setClass(c, Boolean(on)),
        contains: (c) => classes.has(c)
      };
      const setStyle = (key, value) => {
        this.styles[key] = String(value);
        record(name, "style", key, String(value));
      };
      this.styles = {};
      this.style = new Proxy({ setProperty: setStyle }, {
        get: (target, key) => target[key] ?? this.styles[key] ?? "",
        set: (_, key, value) => { setStyle(key, value); return true; }
      });
      if (tag === "canvas") {
        const size = { width: Number(attributes.width ?? 300), height: Number(attributes.height ?? 150) };
        for (const key of ["width", "height"]) {
          Object.defineProperty(this, key, {
            get: () => size[key],
            set: (value) => { size[key] = value; record(name, key, "=", value); }
          });
        }
        const context = makeContext(this);
        this.getContext = () => context;
      }
    }
    #text = "";
    get textContent() { return this.#text; }
    set textContent(value) { this.#text = String(value); record(this.harnessName, "text", this.#text); }
    get src() { return this.attributes.src ?? ""; }
    set src(value) { this.setAttribute("src", value); }
    getAttribute(key) { return this.attributes[key] ?? null; }
    setAttribute(key, value) { this.attributes[key] = String(value); record(this.harnessName, key, "=", String(value)); }
    removeAttribute(key) { delete this.attributes[key]; record(this.harnessName, "remove", key); }
    get clientWidth() { return window.innerWidth; }
    get clientHeight() { return window.innerHeight; }
  }

  class EventSource {
    constructor(url) {
      this.url = url;
      this.closed = false;
      sources.push(this);
      record("sse", "connect", url);
    }
    close() {
      if (!this.closed) record("sse", "close", this.url);
      this.closed = true;
    }
    // What the server does. The page may see these even after close(), when they were queued before it.
    open() { this.onopen?.({}); }
    send(state) { this.onmessage?.({ data: typeof state === "string" ? state : JSON.stringify(state) }); }
    fail() { this.onerror?.({}); }
  }

  const window = new Target();
  const document = new Target();
  const script = /<script>([\s\S]*?)<\/script>/.exec(html);
  if (!script) throw new Error("the page has no script");
  const elements = new Map();
  for (const [, tag, text] of html.slice(0, script.index).matchAll(/<([a-z]\w*)((?:\s+[\w-]+="[^"]*")+)\s*\/?>/g)) {
    const attributes = Object.fromEntries([...text.matchAll(/([\w-]+)="([^"]*)"/g)].map(([, k, v]) => [k, v]));
    if (attributes.id) elements.set(attributes.id, new Element(tag, attributes));
  }
  Object.assign(document, {
    hidden,
    body: new Element("body"),
    documentElement: new Element("html"),
    getElementById: (id) => elements.get(id) ?? null,
    createElement: (tag) => new Element(tag)
  });

  const page = {
    window, document, sources, fetches,
    get now() { return now; },
    get(id) {
      const element = elements.get(id);
      if (!element) throw new Error(`the page has no element "${id}"`);
      return element;
    },
    // Connections the page has not closed; url limits them to one endpoint.
    openSources: (url) => sources.filter((s) => !s.closed && (!url || s.url === url)),
    get animating() { return frames.size > 0; },
    get pendingTimers() { return [...timers.values()].map((t) => t.at - now); },
    takeCalls() { const taken = calls; calls = []; return taken; },
    // Runs timers and animation frames in order until ms have passed.
    advance(ms, frameMs = FRAME_MS) {
      const end = now + ms;
      for (;;) {
        const [id, timer] = [...timers].reduce((a, b) => (b[1].at < a[1].at ? b : a), [0, { at: Infinity }]);
        const frameAt = frames.size && !document.hidden ? Math.max(now, lastFrame + frameMs) : Infinity;
        const at = Math.min(timer.at, frameAt);
        if (at > end) break;
        now = Math.max(now, at);
        if (timer.at <= frameAt) {
          timers.delete(id);
          timer.run();
        } else {
          lastFrame = now;
          const due = frames;
          frames = new Map();
          for (const run of due.values()) run(now);
        }
      }
      now = end;
    },
    key(key, modifiers = {}) { window.fire("keydown", { key, ...modifiers }); },
    hide() { document.hidden = true; document.fire("visibilitychange"); },
    show() { document.hidden = false; document.fire("visibilitychange"); },
    resize(w, h, ratio = window.devicePixelRatio) {
      Object.assign(window, { innerWidth: w, innerHeight: h, devicePixelRatio: ratio });
      window.fire("resize");
    },
    // The server's answer to fetch(); the tests replace it to let it fail.
    reply: reply ?? ((url) => (url === "/emoji/art.json" ? { ok: true, json: async () => art } : { ok: true }))
  };

  const later = (run, delay = 0) => {
    timers.set(nextId, { at: now + Math.max(0, delay), run });
    return nextId++;
  };
  Object.assign(window, {
    innerWidth: width,
    innerHeight: height,
    devicePixelRatio: dpr,
    frameElement: frameIn ? { parentElement: new Element("main", { id: frameIn }) } : null,
    location: { search: query ? `?${query}` : "", protocol }
  });
  const context = vm.createContext({}); // without the globals of Node.js, so that a missing fake is noticed
  const math = vm.runInContext("Math", context);
  math.random = seededRandom(seed);
  const globals = {
    window, document, console, URLSearchParams, EventSource,
    Math: math,
    Date: { now: () => 1.7e12 + now },
    performance: { now: () => now },
    setTimeout: later,
    clearTimeout: (id) => { timers.delete(id); },
    requestAnimationFrame: (run) => { frames.set(nextId, run); return nextId++; },
    cancelAnimationFrame: (id) => { frames.delete(id); },
    fetch: async (url, options = {}) => {
      fetches.push({ url, method: options.method ?? "GET" });
      record("fetch", options.method ?? "GET", url);
      return page.reply(url);
    }
  };
  // As parameters, because access to the globals of a vm context is several times slower.
  vm.compileFunction(script[1], Object.keys(globals), { parsingContext: context })(...Object.values(globals));
  return page;
}
