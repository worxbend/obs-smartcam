// The tabs of the playground. Only the demo that can be seen runs.
(() => {
  const demos = { reactions: createReactionsDemo(), gimbal: createGimbalDemo(), masks: createMaskDemo() };
  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  const tabPanels = document.querySelectorAll(".tab-panel");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let activeTab = "reactions";
  let onScreen = true;

  function syncDemos() {
    for (const [tab, demo] of Object.entries(demos)) {
      demo.setActive(tab === activeTab && onScreen && !document.hidden, reducedMotion.matches);
    }
  }

  function activateTab(tab) {
    activeTab = tab;
    tabBtns.forEach((b) => {
      const on = b.dataset.tab === tab;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
      b.setAttribute("tabindex", on ? "0" : "-1");
    });
    tabPanels.forEach((p) => {
      const on = p.id === `panel-${tab}`;
      p.classList.toggle("active", on);
      p.hidden = !on;
    });
    syncDemos();
  }

  tabBtns.forEach((btn, i) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      const last = tabBtns.length - 1;
      const next = {
        ArrowRight: i === last ? 0 : i + 1, ArrowDown: i === last ? 0 : i + 1,
        ArrowLeft: i === 0 ? last : i - 1, ArrowUp: i === 0 ? last : i - 1,
        Home: 0, End: last
      }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      activateTab(tabBtns[next].dataset.tab);
      tabBtns[next].focus();
    });
  });

  document.addEventListener("visibilitychange", syncDemos);
  reducedMotion.addEventListener("change", syncDemos);
  if (typeof IntersectionObserver !== "undefined") {
    new IntersectionObserver((entries) => {
      onScreen = entries[entries.length - 1].isIntersecting;
      syncDemos();
    }, { threshold: 0.01 }).observe(document.querySelector(".playground-shell"));
  }

  window.addEventListener("blur", () => {
    demos.gimbal.releasePointer();
    demos.masks.releasePointer();
  });

  // The browser may keep the page and show it again later (back/forward cache).
  window.addEventListener("pagehide", () => {
    for (const demo of Object.values(demos)) demo.setActive(false, reducedMotion.matches);
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) syncDemos();
  });
})();
