#include "overlay/overlay_renderer.hpp"

#include "overlay/flat_face.hpp"
#include "overlay/flat_reaction.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>

namespace ofe {

namespace {

constexpr size_t kMaxEffects = 3;
constexpr int64_t kEmojiFadeMs = 160;

} // namespace

OverlayRenderer::OverlayRenderer(const OverlayConfig& cfg) : cfg_(cfg) {}

void OverlayRenderer::update(const EmotionState& emotion, const ReactionState& reaction,
                             const FramingState& framing, int64_t now_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg_.reactions) {
        std::erase_if(effects_, [&](const Effect& fx) {
            return now_ms - fx.start_ms >= reaction_duration_ms(fx.kind);
        });
        if (reaction.active && reaction.reaction != ReactionKind::None && reaction.trigger_id != last_trigger_id_) {
            last_trigger_id_ = reaction.trigger_id;
            Effect fx;
            fx.kind = reaction.reaction;
            fx.start_ms = now_ms;
            fx.seed = static_cast<uint32_t>(reaction.trigger_id) * 7919u + static_cast<uint32_t>(now_ms);
            std::tie(fx.anchor_x, fx.anchor_y) = framed_anchor(reaction);
            if (effects_.size() >= kMaxEffects) effects_.erase(effects_.begin());
            effects_.push_back(fx);
        }
    }

    if (cfg_.emotion) {
        const bool show = emotion.visible && !emotion.calibrating &&
                          emotion.emotion_index >= 0 && emotion.emotion_index < kNumEmotions;
        const bool appearing = show && !emoji_.shown;
        if (show != emoji_.shown || (show && emotion.emotion_index != emoji_.index)) {
            emoji_.changed_ms = now_ms;
        }
        emoji_.shown = show;
        if (show) {
            emoji_.ever_shown = true;
            emoji_.index = emotion.emotion_index;
            // Beside the face, matching /emotion?track=1&framed=1.
            const NormalizedBox& box = framing.face_rel;
            if (box.valid) {
                const float tx = std::clamp(box.x + box.w * 0.55f, 0.08f, 0.92f);
                const float ty = std::clamp(box.y - box.h * 0.42f, 0.10f, 0.88f);
                const float dt = static_cast<float>(std::clamp<int64_t>(now_ms - emoji_.moved_ms, 0, 1000)) * 0.001f;
                const float k = appearing ? 1.0f : 1.0f - std::exp(-dt / 0.09f);
                emoji_.x += (tx - emoji_.x) * k;
                emoji_.y += (ty - emoji_.y) * k;
            }
            emoji_.moved_ms = now_ms;
        }
    }
}

bool OverlayRenderer::emoji_visible(int64_t now_ms) const {
    return emoji_.shown || (emoji_.ever_shown && now_ms - emoji_.changed_ms < kEmojiFadeMs);
}

bool OverlayRenderer::animating(int64_t now_ms) const {
    std::lock_guard<std::mutex> lk(mu_);
    return emoji_visible(now_ms) || std::any_of(effects_.begin(), effects_.end(), [&](const Effect& fx) {
        return now_ms - fx.start_ms < reaction_duration_ms(fx.kind);
    });
}

bool OverlayRenderer::visible(int64_t now_ms) const {
    return !cfg_.watermark.shapes.empty() || animating(now_ms);
}

void OverlayRenderer::draw(uint8_t* rgb, int width, int height, int64_t now_ms) {
    if (!rgb || width <= 0 || height <= 0) return;
    std::vector<Effect> effects;
    Emoji emoji;
    bool show_emoji = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        effects = effects_;
        emoji = emoji_;
        show_emoji = emoji_visible(now_ms);
    }
    draw_watermark(rgb, width, height, cfg_.watermark); // below the rest, as in the browser
    if (show_emoji) draw_emoji(rgb, width, height, emoji, now_ms);

    std::erase_if(effects, [&](const Effect& fx) { return now_ms - fx.start_ms >= reaction_duration_ms(fx.kind); });
    if (effects.empty()) return;
    const double scale = height / 100.0;
    for (const Effect& fx : effects) {
        const double t = static_cast<double>(std::max<int64_t>(0, now_ms - fx.start_ms)) / 1000.0;
        fill_shapes(rgb, width, height,
                    reaction_shapes(fx.kind, t, fx.seed, width / scale, static_cast<double>(fx.anchor_x), static_cast<double>(fx.anchor_y)),
                    scale, 0.0, 0.0);
    }
}

void OverlayRenderer::draw_emoji(uint8_t* rgb, int width, int height, const Emoji& e, int64_t now_ms) const {
    const int64_t age = std::max<int64_t>(0, now_ms - e.changed_ms);
    const double shrink = e.shown ? 1.0 : std::max(0.0, 1.0 - static_cast<double>(age) / static_cast<double>(kEmojiFadeMs));
    const double size = 0.125 * std::min(width, height);
    // Keep the whole face inside the frame, even when it is near an edge.
    const auto fit = [&](float at, int length) {
        const double room = std::min(length / 2.0, size * (0.5 + kFaceMargin / 200.0));
        return std::clamp(static_cast<double>(at) * length, room, length - room);
    };
    const double scale = size / 100.0 * shrink;
    fill_shapes(rgb, width, height, face_shapes(e.index, now_ms, e.shown ? age : -1), scale,
                fit(e.x, width) - 50.0 * scale, fit(e.y, height) - 50.0 * scale);
}

} // namespace ofe
