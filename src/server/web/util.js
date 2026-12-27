// Small helpers for the overlay pages and the site.
function clamp(v, lo, hi) {
  if (typeof v !== "number" || Number.isNaN(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}
