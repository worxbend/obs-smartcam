// Playground: the faces of the emotions.
(() => {
  const CONFIDENCE = {
    Happiness: "94%", Surprise: "91%", Anger: "88%", Sadness: "89%", Fear: "86%", Disgust: "84%", Contempt: "82%", Neutral: "96%"
  };

  const face = document.getElementById("emotion-hero-img");
  const nameEl = document.getElementById("emotion-name");
  const confidenceEl = document.getElementById("emotion-conf");
  const pill = document.getElementById("emotion-pill");
  const toggleLabelBtn = document.getElementById("toggle-label");
  const cards = document.querySelectorAll(".emotion-card");

  function selectEmotion(name) {
    face.src = `./assets/emojis/${name}.svg`;
    face.alt = `${name} emoji`;
    face.classList.remove("pop");
    void face.offsetWidth; // restarts the animation
    face.classList.add("pop");
    nameEl.textContent = name;
    confidenceEl.textContent = CONFIDENCE[name];
    choose(cards, [...cards].find((c) => c.dataset.emotion === name), "active");
  }

  cards.forEach((c) => c.addEventListener("click", () => selectEmotion(c.dataset.emotion)));
  toggleLabelBtn.addEventListener("click", () => {
    const on = toggleLabelBtn.classList.toggle("on");
    toggleLabelBtn.setAttribute("aria-pressed", on ? "true" : "false");
    pill.style.opacity = on ? "1" : "0";
  });
  selectEmotion("Happiness");
})();
