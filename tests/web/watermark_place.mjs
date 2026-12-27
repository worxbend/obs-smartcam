// Checks that /camera puts the watermark inside the visible picture, for every shape and size.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const page = readFileSync(new URL("../../src/server/web/camera.html", import.meta.url), "utf8");
const from = page.indexOf("// --- watermark placement:"), to = page.indexOf("// --- end watermark placement");
assert(from >= 0 && to > from, "camera.html: watermark placement markers not found");
const watermarkBox = new Function(page.slice(from, to) + "return watermarkBox;")();

const plain = { contain: false, round: 0, centerY: 0.5, radius: 0, left: false };
const near = (a, b) => Math.abs(a - b) < 1e-6;

// Same size and margin as in the virtual camera (overlay_test): 9% and 3%.
const wide = watermarkBox(1280, 720, 16 / 9, 3.4, plain);
assert(near(wide.h, 64.8) && near(wide.x + wide.w, 1280 - 21.6) && near(wide.y + wide.h, 720 - 21.6));
// Away from the debug minimap, which takes the right 188 pixels.
const debug = watermarkBox(1280, 720, 16 / 9, 3.4, { ...plain, left: true });
assert(near(debug.x, 21.6) && debug.x + debug.w < 1280 - 188 && debug.y === wide.y);

let cases = 0;
for (const [sw, sh] of [[1920, 1080], [1280, 720], [720, 720], [405, 720], [320, 90], [90, 900]]) {
  for (const picture of [16 / 9, 1, 9 / 16, NaN]) {
    for (const aspect of [2.9, 3.4, 6]) {
      for (const contain of [false, true]) {
        for (const look of [{}, { left: true }, { radius: 24 }, { radius: 80, left: true }, { radius: 4096 }, { round: 0.5 },
          { round: 0.37 }, { round: 0.32, centerY: 0.54 }, { round: 0.18 }]) {
          const all = { ...plain, contain, ...look };
          const { x, y, w, h } = watermarkBox(sw, sh, picture, aspect, all);
          const where = JSON.stringify({ sw, sh, picture, aspect, ...all, x, y, w, h });
          assert(w > 0 && h > 0 && near(w / h, aspect), where);
          const pw = contain && picture ? Math.min(sw, sh * picture) : sw, ph = contain && picture ? Math.min(sh, sw / picture) : sh;
          assert(x >= (sw - pw) / 2 && x + w <= (sw + pw) / 2 && y >= (sh - ph) / 2 && y + h <= (sh + ph) / 2, where);
          for (const [cx, cy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) {
            if (all.round) {
              assert(Math.hypot(cx - sw / 2, cy - sh * all.centerY) <= all.round * Math.min(sw, sh), where);
            } else {
              const r = Math.min(all.radius, sw / 2, sh / 2);
              const dx = Math.max(r - cx, cx - (sw - r), 0), dy = Math.max(r - cy, cy - (sh - r), 0);
              assert(Math.hypot(dx, dy) <= r + 1e-6 || !(dx && dy), where);
            }
          }
          cases += 1;
        }
      }
    }
  }
}
console.log(`ok: ${cases} placements are inside the picture`);
