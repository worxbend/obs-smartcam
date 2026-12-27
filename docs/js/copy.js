// The copy buttons.
(() => {
  async function copyText(text, btn) {
    let ok = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        ok = true;
      } catch {
        ok = false;
      }
    }
    if (!ok) {
      const prevFocus = document.activeElement;
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.setAttribute("aria-hidden", "true");
      ta.style.position = "fixed";
      ta.style.top = "0";
      ta.style.left = "0";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      try {
        ta.select();
        ok = typeof document.execCommand === "function" && document.execCommand("copy") === true;
      } catch {
        ok = false;
      } finally {
        if (ta.parentNode) ta.parentNode.removeChild(ta);
        if (prevFocus && typeof prevFocus.focus === "function" && prevFocus.isConnected !== false) {
          prevFocus.focus({ preventScroll: true });
        }
      }
    }
    if (!btn) return;
    const prev = btn.dataset.prevText || btn.textContent;
    btn.dataset.prevText = prev;
    btn.classList.toggle("copied", ok);
    btn.classList.toggle("copy-failed", !ok);
    btn.textContent = ok ? "Copied!" : "Copy failed";
    clearTimeout(btn._copyTimer);
    btn._copyTimer = setTimeout(() => {
      btn.classList.remove("copied", "copy-failed");
      btn.textContent = prev;
    }, 1600);
  }

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const el = document.getElementById(btn.dataset.copyTarget);
      if (el) copyText(el.textContent.replace(/^\$\s*/, "").trim(), btn);
    });
  });
})();
