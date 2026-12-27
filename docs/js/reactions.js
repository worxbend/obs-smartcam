// Playground: the gesture reactions.
function createReactionsDemo() {
  const player = createReactionPlayer(document.getElementById("vfx-canvas"));
  const status = document.getElementById("vfx-status");
  const prompt = document.getElementById("vfx-prompt");

  const REACTION_META = {
    hearts: "Two-Hand Heart (🫶) · Folded two-tone hearts",
    balloons: "1× Peace Sign (✌️) · Two-tone balloons",
    confetti: "2× Peace Signs (✌️✌️) · Paper, ribbons and stars",
    fireworks: "2× Thumbs Up (👍👍) · Peonies, rings and golden willows",
    rain: "2× Thumbs Down (👎👎) · Meteor shower",
    lasers: "2× Rock-On (🤘🤘) · Notes, guitars, microphones and waves",
    thumbs_up: "1× Thumbs Up (👍)",
    thumbs_down: "1× Thumbs Down (👎)"
  };

  document.querySelectorAll("[data-vfx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      player.trigger(btn.dataset.vfx);
      prompt.classList.add("faded");
      status.textContent = REACTION_META[btn.dataset.vfx];
    });
  });

  return {
    setActive(on) {
      if (on) {
        player.resume();
      } else {
        player.pause();
        player.clear();
      }
    }
  };
}
