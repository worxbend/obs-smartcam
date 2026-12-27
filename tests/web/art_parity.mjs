// Checks that the pages draw the same reactions and faces as the C++ code (virtual camera, SVG files).
// Usage: node art_parity.mjs <path to art_dump>
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

const MAX_POINT_ERROR = 1e-5; // art_dump prints six decimals

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");
function between(path, start, end) {
  const text = read(path), from = text.indexOf(start), to = text.indexOf(end);
  assert(from >= 0 && to > from, `${path}: markers "${start}" and "${end}" not found`);
  return text.slice(from, to);
}

const dump = execFileSync(process.argv[2], { encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });
const [artJson, ...lines] = dump.trimEnd().split("\n");
const art = JSON.parse(artJson);

const document = { createElement: () => ({ getContext: () => ({}) }) };
const clamp = (v, lo, hi) => (typeof v !== "number" || Number.isNaN(v) ? lo : v < lo ? lo : v > hi ? hi : v);
const { reactionShapes, EFFECTS } = new Function("document", "clamp", "loaded",
  between("src/server/web/reactions.html", "// --- flat reactions:", "// --- end flat reactions") +
  "art = loaded; return { reactionShapes, EFFECTS };")(document, clamp, art);
const faceShapes = new Function(
  between("src/server/web/emotion.html", "// --- flat faces:", "// --- end flat faces") + "return faceShapes;")();

const pageShapes = {
  R: (kind, ...numbers) => reactionShapes(kind, ...numbers),
  F: (emotion, t, sinceSwitch) => faceShapes(art.outlines, art.faces[emotion], t, sinceSwitch)
    .map(({ color, points }) => ({ top: color, bottom: color, group: 0, opacity: 1, points }))
};

const cases = { D: 0, R: 0, F: 0 };
for (const line of lines) {
  const [head, ...shapes] = line.split(" | ");
  const [type, name, ...args] = head.split(" ");
  cases[type] += 1;
  if (type === "D") {
    assert.equal(Math.round(EFFECTS[name][0] * 1000), Number(args[0]), `${name}: duration`);
    continue;
  }
  const page = pageShapes[type](name, ...args.map(Number));
  assert.equal(page.length, shapes.length, `${head}: number of shapes`);
  shapes.forEach((shape, i) => {
    const where = `${head}: shape ${i}`;
    const [top, bottom, group, opacity, ...points] = shape.split(" ").map(Number);
    const p = page[i];
    assert.deepEqual([p.top, p.bottom, p.group], [top, bottom, group], `${where}: colors and group`);
    assert(Math.abs(p.opacity - opacity) <= MAX_POINT_ERROR, `${where}: opacity ${p.opacity}, C++ has ${opacity}`);
    assert.equal(p.points.length, points.length, `${where}: number of points`);
    points.forEach((v, k) => {
      assert(Math.abs(p.points[k] - v) <= MAX_POINT_ERROR, `${where}: coordinate ${k} is ${p.points[k]}, C++ has ${v}`);
    });
  });
}
assert(cases.D === 8 && cases.R > 0 && cases.F > 0, `art_dump printed too little: ${JSON.stringify(cases)}`);

// The site has its own copy of the outlines that the reactions use.
const siteArt = JSON.parse(/^ *const art = (.*);$/m.exec(read("docs/vfx.js"))[1]);
assert.deepEqual(siteArt.outlines, art.outlines.slice(0, siteArt.outlines.length), "docs/vfx.js: outlines");
assert(siteArt.outlines.length >= 3, "docs/vfx.js: outlines missing");

console.log(`ok: ${cases.R} reaction pictures and ${cases.F} face pictures match`);
