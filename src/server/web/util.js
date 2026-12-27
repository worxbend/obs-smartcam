// Small helpers for the overlay pages and the site.
function clamp(v, lo, hi) {
  if (typeof v !== "number" || Number.isNaN(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

// The number in a URL parameter, or fallback if there is none.
function parseNum(raw, fallback) {
  if (typeof raw !== "string" || raw.trim() === "") return fallback;
  const v = Number(raw);
  return Number.isFinite(v) ? v : fallback;
}
