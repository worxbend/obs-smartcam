#include "features/emotion_trigger.hpp"

#include "features/format_utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace ofe {

namespace {

void set_emotion(EmotionState& state, int index, float confidence) {
    state.emotion_index = index;
    state.emotion = kEmotionNames[index];
    state.emoji = kEmotionEmojis[index];
    state.confidence = confidence;
}

} // namespace

EmotionTrigger::EmotionTrigger(const TriggerConfig& cfg) : cfg_(cfg) {
    cfg_.threshold = clamp_finite(cfg_.threshold, TriggerConfig::kMinThreshold, TriggerConfig::kMaxThreshold, 0.65f);
    cfg_.hysteresis = clamp_finite(cfg_.hysteresis, 0.0f, cfg_.threshold * TriggerConfig::kMaxHysteresisShare, 0.10f);
    cfg_.smooth_alpha = clamp_finite(cfg_.smooth_alpha, 0.0f, 0.95f, 0.45f);
    cfg_.hold_ms = std::clamp<int64_t>(cfg_.hold_ms, 0, 600000);
}

EmotionState EmotionTrigger::update(const EmotionPrediction& pred, const NormalizedBox& box, int64_t now_ms) {
    if (has_last_ms_ && now_ms < last_ms_) {
        return state_;
    }
    has_last_ms_ = true;
    last_ms_ = now_ms;

    const float pred_valence = sanitize_finite(pred.valence, 0.0f);
    const float pred_arousal = sanitize_finite(pred.arousal, 0.0f);

    if (!has_ema_ || cfg_.smooth_alpha <= 0.0f) {
        for (int i = 0; i < kNumEmotions; ++i) {
            ema_probs_[i] = clamp_finite(pred.probs[i], 0.0f, 1.0f, 0.0f);
        }
        ema_valence_ = pred_valence;
        ema_arousal_ = pred_arousal;
        has_ema_ = true;
    } else {
        const float k = cfg_.smooth_alpha;
        const float inv = 1.0f - k;
        for (int i = 0; i < kNumEmotions; ++i) {
            const float p = clamp_finite(pred.probs[i], 0.0f, 1.0f, 0.0f);
            ema_probs_[i] = k * ema_probs_[i] + inv * p;
        }
        ema_valence_ = k * ema_valence_ + inv * pred_valence;
        ema_arousal_ = k * ema_arousal_ + inv * pred_arousal;
    }

    int best_enabled = -1;
    float best_prob = -1.0f;
    for (int i = 0; i < kNumEmotions; ++i) {
        if (cfg_.enabled[i] && ema_probs_[i] > best_prob) {
            best_prob = ema_probs_[i];
            best_enabled = i;
        }
    }

    const float release_thres = std::max(0.01f, cfg_.threshold - cfg_.hysteresis);

    auto sync_hidden_state = [&]() {
        state_.visible = false;
        if (best_enabled >= 0 && best_prob > 0.0f) {
            set_emotion(state_, best_enabled, best_prob);
        } else {
            set_emotion(state_, kNeutralEmotionIndex, 0.0f);
        }
    };

    if (best_enabled >= 0 && best_prob >= cfg_.threshold) {
        hold_until_ms_ = state_.visible
                             ? std::max(hold_until_ms_, saturating_add_i64(now_ms, cfg_.hold_ms))
                             : saturating_add_i64(now_ms, cfg_.hold_ms);
        state_.visible = true;
        set_emotion(state_, best_enabled, best_prob);
    } else if (state_.visible) {
        const bool cur_valid = (state_.emotion_index >= 0 && state_.emotion_index < kNumEmotions);
        const float cur_prob = cur_valid ? ema_probs_[state_.emotion_index] : 0.0f;
        if (cur_valid && cfg_.enabled[state_.emotion_index] && cur_prob >= release_thres) {
            state_.confidence = cur_prob;
            hold_until_ms_ = std::max(hold_until_ms_, saturating_add_i64(now_ms, cfg_.hold_ms / 2));
        } else if (now_ms < hold_until_ms_) {
            state_.confidence = cur_prob;
        } else {
            sync_hidden_state();
        }
    } else {
        sync_hidden_state();
    }

    state_.enabled = true;
    state_.has_va = pred.has_va;
    state_.valence = ema_valence_;
    state_.arousal = ema_arousal_;
    state_.face_box = box;
    state_.timestamp_ms = now_ms;
    ++state_.seq;
    return state_;
}

EmotionState EmotionTrigger::update_no_face(int64_t now_ms) {
    if (has_last_ms_ && now_ms < last_ms_) {
        return state_;
    }
    has_last_ms_ = true;
    last_ms_ = now_ms;

    has_ema_ = false;
    if (!state_.visible || now_ms >= hold_until_ms_) {
        state_.visible = false;
        set_emotion(state_, kNeutralEmotionIndex, 0.0f);
        state_.valence = 0.0f;
        state_.arousal = 0.0f;
        ema_valence_ = 0.0f;
        ema_arousal_ = 0.0f;
    }
    state_.enabled = true;
    state_.face_box.valid = false;
    state_.framed_box.valid = false;
    state_.timestamp_ms = now_ms;
    ++state_.seq;
    return state_;
}

void EmotionTrigger::clear_active() {
    has_ema_ = false;
    hold_until_ms_ = 0;
    ema_probs_.fill(0.0f);
    ema_valence_ = 0.0f;
    ema_arousal_ = 0.0f;
    state_.visible = false;
    set_emotion(state_, kNeutralEmotionIndex, 0.0f);
    state_.valence = 0.0f;
    state_.arousal = 0.0f;
    state_.face_box.valid = false;
    state_.framed_box.valid = false;
}

NeutralCalibrator::NeutralCalibrator(int64_t duration_ms, float neutral_bias)
    : duration_ms_(std::clamp<int64_t>(duration_ms, kMinDurationMs, 60000)),
      neutral_bias_(clamp_finite(neutral_bias, 0.0f, 6.0f, 2.5f)) {}

void NeutralCalibrator::start(int64_t now_ms) {
    calibrating_ = true;
    start_ms_ = now_ms;
    samples_ = 0;
    sum_.fill(0.0);
}

void NeutralCalibrator::reset() {
    calibrating_ = false;
    calibrated_ = false;
    samples_ = 0;
    sum_.fill(0.0);
    baseline_.fill(0.0f);
}

bool NeutralCalibrator::feed_sample(const EmotionPrediction& pred, int64_t now_ms) {
    if (!calibrating_ || now_ms < start_ms_) return false;
    for (int i = 0; i < kNumEmotions; ++i) {
        if (!std::isfinite(pred.logits[i])) {
            return false;
        }
    }
    if (samples_ == 0) {
        start_ms_ = now_ms; // time the face, not the wait for one
    }
    for (int i = 0; i < kNumEmotions; ++i) {
        sum_[i] += static_cast<double>(pred.logits[i]);
    }
    ++samples_;
    if (saturating_sub_i64(now_ms, start_ms_) >= duration_ms_ && samples_ >= 5) {
        for (int i = 0; i < kNumEmotions; ++i) {
            baseline_[i] = static_cast<float>(sum_[i] / static_cast<double>(samples_));
        }
        calibrating_ = false;
        calibrated_ = true;
        return true;
    }
    return false;
}

EmotionPrediction NeutralCalibrator::apply(const EmotionPrediction& pred) const {
    if (!calibrated_) return pred;

    for (int i = 0; i < kNumEmotions; ++i) {
        if (!std::isfinite(pred.logits[i])) {
            EmotionPrediction safe = pred;
            int best = kNeutralEmotionIndex; // stays if all probs sanitize to 0.0f
            float best_p = 0.0f;
            for (int j = 0; j < kNumEmotions; ++j) {
                safe.logits[j] = sanitize_finite(safe.logits[j], 0.0f);
                safe.probs[j] = clamp_finite(safe.probs[j], 0.0f, 1.0f, 0.0f);
                if (safe.probs[j] > best_p) {
                    best_p = safe.probs[j];
                    best = j;
                }
            }
            safe.top_index = best;
            safe.top_confidence = safe.probs[best];
            safe.valence = sanitize_finite(safe.valence, 0.0f);
            safe.arousal = sanitize_finite(safe.arousal, 0.0f);
            return safe;
        }
    }

    EmotionPrediction out = pred;
    out.valence = sanitize_finite(out.valence, 0.0f);
    out.arousal = sanitize_finite(out.arousal, 0.0f);
    constexpr double kMaxFloat = static_cast<double>(std::numeric_limits<float>::max());
    constexpr double kMinFloat = static_cast<double>(std::numeric_limits<float>::lowest());
    std::array<double, kNumEmotions> adj_d{};
    for (int i = 0; i < kNumEmotions; ++i) {
        double adj = static_cast<double>(pred.logits[i]) - static_cast<double>(baseline_[i]);
        if (i == kNeutralEmotionIndex) {
            adj += static_cast<double>(neutral_bias_);
        }
        adj_d[i] = adj;
        out.logits[i] = static_cast<float>(std::clamp(adj, kMinFloat, kMaxFloat));
    }

    double max_l = adj_d[0];
    for (int i = 1; i < kNumEmotions; ++i) {
        max_l = std::max(max_l, adj_d[i]);
    }

    double sum = 0.0;
    std::array<double, kNumEmotions> exp_v{};
    for (int i = 0; i < kNumEmotions; ++i) {
        exp_v[i] = std::exp(adj_d[i] - max_l);
        sum += exp_v[i];
    }

    int best = 0;
    const double denom = std::max(1e-9, sum);
    for (int i = 0; i < kNumEmotions; ++i) {
        out.probs[i] = static_cast<float>(exp_v[i] / denom);
        if (out.probs[i] > out.probs[best]) {
            best = i;
        }
    }
    out.top_index = best;
    out.top_confidence = out.probs[best];
    return out;
}

std::string emotion_state_to_json(const EmotionState& st) {
    std::ostringstream os = make_json_stream();
    os << "{"
       << "\"enabled\":" << (st.enabled ? "true" : "false") << ","
       << "\"visible\":" << (st.visible ? "true" : "false") << ","
       << "\"calibrating\":" << (st.calibrating ? "true" : "false") << ","
       << "\"emotion\":";
    write_json_string(os, st.emotion);
    os << ",\"emoji\":";
    write_json_string(os, st.emoji);
    os << ",\"confidence\":" << sanitize_finite(st.confidence, 0.0f) << ","
       << "\"has_va\":" << (st.has_va ? "true" : "false") << ","
       << "\"valence\":" << sanitize_finite(st.valence, 0.0f) << ","
       << "\"arousal\":" << sanitize_finite(st.arousal, 0.0f) << ","
       << "\"box\":";
    write_box_json(os, st.face_box);
    os << ",\"framed_box\":";
    write_box_json(os, st.framed_box);
    os << ",\"ts\":" << st.timestamp_ms << ","
       << "\"seq\":" << st.seq
       << "}";
    return os.str();
}

bool parse_emotion_list(const std::string& csv, std::array<bool, kNumEmotions>& out, std::string& err) {
    std::array<bool, kNumEmotions> parsed{};
    parsed.fill(false);
    std::stringstream ss(csv);
    std::string token;
    int count = 0;
    while (std::getline(ss, token, ',')) {
        const std::string t = to_lower(trim(token));
        if (t.empty()) continue;
        if (t == "all") {
            parsed.fill(true);
            count = kNumEmotions;
            continue;
        }
        bool matched = false;
        for (int i = 0; i < kNumEmotions; ++i) {
            if (to_lower(kEmotionNames[i]) == t) {
                parsed[i] = true;
                matched = true;
                ++count;
                break;
            }
        }
        if (!matched) {
            err = "Unknown emotion name: '" + token + "' (valid: Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness, Surprise, all)";
            return false;
        }
    }
    if (count == 0) {
        err = "Empty emotion list";
        return false;
    }
    out = parsed;
    return true;
}

void compute_emotion_roi(const FaceBox& f, bool is_scrfd, int frame_w, int frame_h,
                         int& rx1, int& ry1, int& rx2, int& ry2) {
    if (frame_w <= 0 || frame_h <= 0) {
        rx1 = 0;
        ry1 = 0;
        rx2 = 0;
        ry2 = 0;
        return;
    }
    if (!std::isfinite(f.x1) || !std::isfinite(f.y1) ||
        !std::isfinite(f.x2) || !std::isfinite(f.y2)) {
        rx1 = 0;
        ry1 = 0;
        rx2 = frame_w;
        ry2 = frame_h;
        return;
    }
    float x1 = f.x1;
    float y1 = f.y1;
    float x2 = f.x2;
    float y2 = f.y2;
    if (is_scrfd) {
        const float cx = 0.5f * x1 + 0.5f * x2;
        const float w = std::max(1.0f, x2 - x1);
        const float h = std::max(1.0f, y2 - y1);
        y1 -= 0.03f * h;
        y2 -= 0.04f * h;
        const float adj_h = std::max(1.0f, y2 - y1);
        const float adj_w = std::max(w * 1.04f, adj_h * 0.78f);
        x1 = cx - adj_w * 0.5f;
        x2 = cx + adj_w * 0.5f;
    }
    const float fw = static_cast<float>(frame_w);
    const float fh = static_cast<float>(frame_h);
    const float clamped_x1 = clamp_finite(x1, 0.0f, std::max(0.0f, fw - 1.0f), 0.0f);
    const float clamped_y1 = clamp_finite(y1, 0.0f, std::max(0.0f, fh - 1.0f), 0.0f);
    const float clamped_x2 = clamp_finite(x2, 0.0f, fw, fw);
    const float clamped_y2 = clamp_finite(y2, 0.0f, fh, fh);

    rx1 = std::clamp(static_cast<int>(std::lround(clamped_x1)), 0, frame_w - 1);
    ry1 = std::clamp(static_cast<int>(std::lround(clamped_y1)), 0, frame_h - 1);
    rx2 = std::clamp(static_cast<int>(std::lround(clamped_x2)), rx1 + 1, frame_w);
    ry2 = std::clamp(static_cast<int>(std::lround(clamped_y2)), ry1 + 1, frame_h);
}

} // namespace ofe
