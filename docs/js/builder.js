// The builder of browser source URLs.
(() => {
  const routeOpts = document.querySelectorAll(".route-opt");
  const builderControls = document.getElementById("builder-controls");
  const builderUrlEl = document.getElementById("builder-url");
  const builderSizeEl = document.getElementById("builder-size");
  const builderModeEl = document.getElementById("builder-mode");
  const builderTipEl = document.getElementById("builder-tip");

  const ROUTE_CONFIG = {
    "/camera": {
      size: "1280 × 720 (or 600 × 600)",
      mode: "MJPEG + Motion/Framing SSE",
      tip: "Tip: Try shape=fireball or flame for live fire aura (enabled by default), or shape=fluid with border=1 for a colored liquid aura! Press S to cycle shapes or P to cycle palettes in OBS Interact.",
      options: [
        { key: "mirror", label: "mirror=1 (selfie flip)", type: "bool", def: true },
        { key: "shape", label: "shape", type: "select", choices: ["", "circle", "rounded", "fluid", "flame", "fireball"], def: "" },
        { key: "palette", label: "palette", type: "select", choices: ["", "fire", "blue", "plasma", "emerald", "void"], def: "" },
        { key: "border", label: "border", type: "select", choices: ["", "1", "0"], def: "" },
        { key: "fit", label: "fit", type: "select", choices: ["", "cover", "contain"], def: "" },
        { key: "debug", label: "debug=1 (minimap HUD)", type: "bool", def: false }
      ]
    },
    "/reactions": {
      size: "1280 × 720 (match canvas)",
      mode: "60 FPS Canvas VFX SSE",
      tip: "Tip: Add ?debug=1 and press keys 1–8 in OBS Interact mode to preview all 8 VFX.",
      options: [
        { key: "framed", label: "framed=1 (align with /camera)", type: "bool", def: true },
        { key: "mirror", label: "mirror=1 (match mirrored cam)", type: "bool", def: true },
        { key: "debug", label: "debug=1 (hold bar + poses)", type: "bool", def: false }
      ]
    },
    "/emotion": {
      size: "1280 × 720 (tracked) or 400 × 400",
      mode: "Animated Emotion SSE",
      tip: "Tip: Enable track=1 & framed=1 to float emojis right beside your face over /camera.",
      options: [
        { key: "track", label: "track=1 (follow face)", type: "bool", def: true },
        { key: "framed", label: "framed=1 (align with /camera)", type: "bool", def: true },
        { key: "mirror", label: "mirror=1 (selfie flip)", type: "bool", def: true },
        { key: "label", label: "label=1 (name + confidence)", type: "bool", def: false },
        { key: "style", label: "style", type: "select", choices: ["", "unicode"], def: "" },
        { key: "debug", label: "debug=1 (preview 1–8, C cal)", type: "bool", def: false }
      ]
    },
    "/mask": {
      size: "600 × 600",
      mode: "Movement-Reactive Mask / Fire Ring",
      tip: "Tip: Reacts live to face & body movement! Use mode=mask for white OBS Alpha/Color Mask, or mode=ring to layer a hollow glowing fireball/flame frame over any camera.",
      options: [
        { key: "style", label: "style", type: "select", choices: ["", "fluid", "flame", "fireball"], def: "fireball" },
        { key: "mode", label: "mode", type: "select", choices: ["", "mask", "ring", "fire"], def: "ring" },
        { key: "palette", label: "palette", type: "select", choices: ["", "fire", "blue", "plasma", "emerald", "void"], def: "" },
        { key: "mirror", label: "mirror=1 (match selfie flip)", type: "bool", def: true },
        { key: "reactive", label: "reactive=1 (also emotion-reactive)", type: "bool", def: false },
        { key: "preview", label: "preview=1 (mouse test + grid)", type: "bool", def: false },
        { key: "debug", label: "debug=1 (motion telemetry HUD)", type: "bool", def: false }
      ]
    }
  };

  let currentRoute = "/camera";
  let currentVals = {};
  let builderControlEls = {};

  function isDynamicCameraShape(s) {
    return s === "fluid" || s === "flame" || s === "fireball";
  }

  function setBuilderOptionDisabled(key, disabled) {
    const entry = builderControlEls[key];
    if (!entry) return;
    entry.input.disabled = disabled;
    entry.label.classList.toggle("is-disabled", disabled);
  }

  function updateBuilderUrl(changedKey = "") {
    const cfg = ROUTE_CONFIG[currentRoute];
    const params = new URLSearchParams();
    let isFluidCamera = false;
    let autoFluidBorder = false;
    const disabledKeys = new Set();

    if (currentRoute === "/camera") {
      const dynamicShape = isDynamicCameraShape(currentVals.shape);
      isFluidCamera = currentVals.shape === "fluid";

      if (!dynamicShape) {
        disabledKeys.add("border");
        disabledKeys.add("palette");
      } else {
        if (isFluidCamera) {
          if (changedKey === "border" && !currentVals.border) {
            if (currentVals.palette) {
              currentVals.palette = "";
              if (builderControlEls.palette) builderControlEls.palette.input.value = "";
            }
          } else if (Boolean(currentVals.palette) && !currentVals.border) {
            currentVals.border = "1";
            if (builderControlEls.border) builderControlEls.border.input.value = "1";
            autoFluidBorder = true;
          }
        }
        if (currentVals.border === "0") {
          disabledKeys.add("palette");
        }
      }
    } else if (currentRoute === "/emotion") {
      if (!currentVals.track) {
        disabledKeys.add("framed");
        disabledKeys.add("mirror");
      }
    } else if (currentRoute === "/mask") {
      const effectiveStyle = currentVals.style || "fluid";
      const effectiveMode = currentVals.mode || (effectiveStyle === "fluid" ? "mask" : "fire");
      if (effectiveMode === "mask") {
        disabledKeys.add("palette");
      }
    }

    cfg.options.forEach((opt) => {
      const isDisabled = disabledKeys.has(opt.key);
      setBuilderOptionDisabled(opt.key, isDisabled);
      if (isDisabled) return;
      const val = currentVals[opt.key];
      if (opt.type === "bool" && val) {
        params.set(opt.key, "1");
      } else if (opt.type === "select" && val) {
        params.set(opt.key, val);
      }
    });

    let tip = cfg.tip;
    if (isFluidCamera) {
      if (autoFluidBorder) {
        tip = "Tip: shape=fluid needs border=1 for its colored liquid aura, so border was set to 1 for your selected palette (set border: 0 to hide the aura).";
      } else if (!currentVals.border) {
        tip = "Tip: shape=fluid renders a borderless organic clip by default — set border: 1 (or choose a palette) to enable its colored liquid aura.";
      } else if (currentVals.border === "0") {
        tip = "Tip: border=0 hides the colored liquid aura on shape=fluid; set border: 1 to show the liquid aura.";
      } else {
        tip = "Tip: shape=fluid with border=1 renders a movement-reactive colored liquid aura! Pick a palette (default: blue) or press P in OBS Interact to cycle.";
      }
    }

    const qs = params.toString();
    const url = `http://127.0.0.1:8787${currentRoute}${qs ? "?" + qs : ""}`;
    if (builderUrlEl) builderUrlEl.textContent = url;
    if (builderSizeEl) builderSizeEl.textContent = cfg.size;
    if (builderModeEl) builderModeEl.textContent = cfg.mode;
    if (builderTipEl) builderTipEl.textContent = tip;
  }

  function renderBuilderRoute(route) {
    currentRoute = route;
    const cfg = ROUTE_CONFIG[route];
    currentVals = {};
    builderControlEls = {};
    cfg.options.forEach((opt) => { currentVals[opt.key] = opt.def; });

    choose(routeOpts, [...routeOpts].find((btn) => btn.dataset.route === route), "active");

    if (builderControls) {
      builderControls.innerHTML = "";
      cfg.options.forEach((opt) => {
        if (opt.type === "bool") {
          const lbl = document.createElement("label");
          lbl.className = "opt-check";
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.checked = !!opt.def;
          cb.addEventListener("change", () => {
            currentVals[opt.key] = cb.checked;
            updateBuilderUrl(opt.key);
          });
          lbl.appendChild(cb);
          lbl.appendChild(document.createTextNode(opt.label));
          builderControlEls[opt.key] = { label: lbl, input: cb };
          builderControls.appendChild(lbl);
        } else if (opt.type === "select") {
          const wrap = document.createElement("label");
          wrap.className = "opt-check";
          wrap.textContent = `${opt.key}: `;
          const sel = document.createElement("select");
          sel.className = "opt-select";
          opt.choices.forEach((ch) => {
            const o = document.createElement("option");
            o.value = ch;
            o.textContent = ch || "default";
            sel.appendChild(o);
          });
          sel.value = opt.def;
          sel.addEventListener("change", () => {
            currentVals[opt.key] = sel.value;
            updateBuilderUrl(opt.key);
          });
          wrap.appendChild(sel);
          builderControlEls[opt.key] = { label: wrap, input: sel };
          builderControls.appendChild(wrap);
        }
      });
    }
    updateBuilderUrl();
  }

  routeOpts.forEach((btn) => btn.addEventListener("click", () => renderBuilderRoute(btn.dataset.route)));
  renderBuilderRoute("/camera");
})();

// The presets of the command line.
(() => {
  const CLI_PRESETS = {
    full: {
      cmd: "./obs-smartcam --device 0 --quiet",
      note: "Runs all modules simultaneously: gimbal auto-framing (/camera), 8 gesture reactions (/reactions), emotions (/emotion), and fluid mask (/mask)."
    },
    camera: {
      cmd: "./obs-smartcam --device 0 --no-emotion --no-reactions",
      note: "Lighter: auto-framing webcam only, without the MediaPipe hand models and the emotion classifier."
    },
    reactions: {
      cmd: "./obs-smartcam --device 0 --no-emotion",
      note: "Gimbal auto-framing plus hand gesture reactions without emotion recognition."
    },
    square: {
      cmd: "./obs-smartcam --device 0 --frame-aspect 1:1 --frame-size 720x720",
      note: "Perfect 1:1 square auto-framed camera feed for circular or fluid-masked OBS layouts (/camera?shape=circle)."
    },
    emotion: {
      cmd: "./obs-smartcam --device 0 --no-camera --no-reactions --calibrate --emotions Happiness,Surprise,Anger",
      note: "Emotion overlay only with startup neutral-face calibration (skips MJPEG encoding & hand models)."
    },
    background: {
      cmd: "./obs-smartcam --device 0 --remove-background",
      note: "Shows only you on green: add a Chroma Key filter to the camera source in OBS. Use --background blur to keep a blurred room instead."
    }
  };

  const presetTabs = document.querySelectorAll(".preset-tab");
  const presetCmd = document.getElementById("cli-preset-code");
  const presetNote = document.getElementById("cli-preset-note");

  function selectPreset(id) {
    const p = CLI_PRESETS[id] || CLI_PRESETS.full;
    choose(presetTabs, [...presetTabs].find((t) => t.dataset.preset === id), "active");
    if (presetCmd) presetCmd.textContent = p.cmd;
    if (presetNote) presetNote.textContent = p.note;
  }

  presetTabs.forEach((t) => t.addEventListener("click", () => selectPreset(t.dataset.preset)));
  selectPreset("full");
})();
