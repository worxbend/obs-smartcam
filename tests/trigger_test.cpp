#include "features/emotion_session.hpp"
#include "features/emotion_trigger.hpp"
#include "test_macros.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <string>

namespace {

using namespace ofe;

EmotionPrediction make_happy_pred() {
    EmotionPrediction happy;
    happy.probs[4] = 0.80f; // Happiness
    happy.top_index = 4;
    happy.top_confidence = 0.80f;
    happy.has_va = true;
    happy.valence = 0.75f;
    happy.arousal = 0.40f;
    return happy;
}

EmotionPrediction make_neutral_pred() {
    EmotionPrediction neutral;
    neutral.probs[5] = 0.95f;
    return neutral;
}

EmotionPrediction make_resting_angry_pred() {
    EmotionPrediction resting_angry;
    resting_angry.logits = {2.5f, 0.8f, -0.5f, -1.0f, -0.5f, 0.5f, 0.2f, -1.0f};
    return resting_angry;
}

NormalizedBox make_default_box() {
    return NormalizedBox{true, 0.5f, 0.5f, 0.25f, 0.35f};
}

void check_state_identical(const EmotionState& actual, const EmotionState& expected) {
    CHECK(actual.enabled == expected.enabled);
    CHECK(actual.visible == expected.visible);
    CHECK(actual.calibrating == expected.calibrating);
    CHECK(actual.emotion_index == expected.emotion_index);
    CHECK(actual.emotion == expected.emotion);
    CHECK(actual.emoji == expected.emoji);
    CHECK(actual.confidence == expected.confidence);
    CHECK(actual.has_va == expected.has_va);
    CHECK(actual.valence == expected.valence);
    CHECK(actual.arousal == expected.arousal);
    CHECK(actual.face_box.valid == expected.face_box.valid);
    CHECK(actual.face_box.x == expected.face_box.x);
    CHECK(actual.face_box.y == expected.face_box.y);
    CHECK(actual.face_box.w == expected.face_box.w);
    CHECK(actual.face_box.h == expected.face_box.h);
    CHECK(actual.framed_box.valid == expected.framed_box.valid);
    CHECK(actual.framed_box.x == expected.framed_box.x);
    CHECK(actual.framed_box.y == expected.framed_box.y);
    CHECK(actual.framed_box.w == expected.framed_box.w);
    CHECK(actual.framed_box.h == expected.framed_box.h);
    CHECK(actual.timestamp_ms == expected.timestamp_ms);
    CHECK(actual.seq == expected.seq);
}

void test_threshold_hysteresis_hold_and_json() {
    // 1. Threshold trigger, hysteresis, and hold duration
    TriggerConfig cfg;
    cfg.threshold = 0.70f;
    cfg.hysteresis = 0.10f; // release at 0.60
    cfg.smooth_alpha = 0.0f;
    cfg.hold_ms = 1000;
    EmotionTrigger trig(cfg);

    const EmotionPrediction happy = make_happy_pred();
    const EmotionPrediction neutral = make_neutral_pred();
    const NormalizedBox box = make_default_box();

    // Neutral should not trigger by default
    auto s0 = trig.update(neutral, box, 100);
    CHECK(!s0.visible);

    // Happiness >= 0.70 triggers
    auto s1 = trig.update(happy, box, 200);
    CHECK(s1.visible);
    CHECK(s1.emotion == "Happiness");
    CHECK(s1.emoji == "😄");

    // Confidence drops to 0.65 (still above 0.60 hysteresis release) -> stays visible
    EmotionPrediction mild_happy;
    mild_happy.probs[4] = 0.65f;
    auto s2 = trig.update(mild_happy, box, 400);
    CHECK(s2.visible);
    CHECK(s2.emotion == "Happiness");

    // Confidence drops to 0.20 within hold window -> still held visible
    EmotionPrediction low;
    low.probs[4] = 0.20f;
    auto s3 = trig.update(low, box, 600);
    CHECK(s3.visible);

    // After hold expires -> hides
    auto s4 = trig.update(low, box, 2500);
    CHECK(!s4.visible);

    // 2. Custom emotion CSV parser
    std::array<bool, kNumEmotions> mask{};
    std::string err;
    CHECK(parse_emotion_list("Happiness, Surprise", mask, err));
    CHECK(mask[4] && mask[7] && !mask[0] && !mask[5]);
    CHECK(!parse_emotion_list("NotAnEmotion", mask, err));

    // 3. JSON output sanity check
    const std::string json = emotion_state_to_json(s1);
    CHECK(json.find("\"enabled\":true") != std::string::npos);
    CHECK(json.find("\"visible\":true") != std::string::npos);
    CHECK(json.find("\"calibrating\":false") != std::string::npos);
    CHECK(json.find("\"emotion\":\"Happiness\"") != std::string::npos);
    CHECK(json.find("\"valence\":0.7500") != std::string::npos);
    CHECK(json.find("\"framed_box\":{") != std::string::npos);
}

void test_neutral_calibrator_basics() {
    // 4. NeutralCalibrator eliminates resting Anger bias while keeping real expressions strong
    const EmotionPrediction resting_angry = make_resting_angry_pred();
    NeutralCalibrator cal(500, 2.5f);
    cal.start(1000);
    CHECK(cal.is_calibrating());
    CHECK(!cal.is_calibrated());

    for (int k = 0; k < 5; ++k) {
        cal.feed_sample(resting_angry, 1000 + k * 100);
    }
    const bool done = cal.feed_sample(resting_angry, 1600);
    CHECK(done);
    CHECK(!cal.is_calibrating());
    CHECK(cal.is_calibrated());

    // Resting face now classifies strongly as Neutral with Anger suppressed
    auto cal_rest = cal.apply(resting_angry);
    CHECK(cal_rest.top_index == 5); // Neutral
    CHECK(cal_rest.probs[5] > 0.60f);
    CHECK(cal_rest.probs[0] < 0.10f); // Anger suppressed

    // Real smile shoots well above trigger threshold
    EmotionPrediction real_smile = resting_angry;
    real_smile.logits[4] += 4.5f;
    real_smile.logits[5] -= 1.0f;
    auto cal_smile = cal.apply(real_smile);
    CHECK(cal_smile.top_index == 4); // Happiness
    CHECK(cal_smile.probs[4] > 0.85f);
}

void test_update_no_face_clears_confidence() {
    // 5. update_no_face clears confidence when visible transitions to false
    const EmotionPrediction happy = make_happy_pred();
    const NormalizedBox box = make_default_box();

    TriggerConfig nfc;
    nfc.threshold = 0.65f;
    nfc.hold_ms = 500;
    nfc.smooth_alpha = 0.0f;
    EmotionTrigger t(nfc);
    auto st_on = t.update(happy, box, 1000);
    CHECK(st_on.visible && st_on.confidence >= 0.79f);
    auto st_held = t.update_no_face(1200);
    CHECK(st_held.visible);
    auto st_off = t.update_no_face(1600);
    CHECK(!st_off.visible);
    CHECK(st_off.confidence == 0.0f);
}

void test_non_finite_guards_and_json_sanitization() {
    // 6. Non-finite guards in EmotionTrigger, NeutralCalibrator, and JSON serialization
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const EmotionPrediction happy = make_happy_pred();
    const EmotionPrediction resting_angry = make_resting_angry_pred();
    const NormalizedBox box = make_default_box();

    TriggerConfig bad_cfg;
    bad_cfg.threshold = kNaN;
    bad_cfg.hysteresis = kInf;
    bad_cfg.smooth_alpha = kNaN;
    EmotionTrigger safe_trig(bad_cfg);
    auto st = safe_trig.update(happy, box, 100);
    CHECK(std::isfinite(st.confidence) && st.visible);

    NeutralCalibrator safe_cal(500, kNaN);
    safe_cal.start(1000);
    EmotionPrediction bad_sample = resting_angry;
    bad_sample.logits[2] = kNaN;
    CHECK(!safe_cal.feed_sample(bad_sample, 1000));
    CHECK(safe_cal.sample_count() == 0);
    bad_sample.logits[2] = kInf;
    CHECK(!safe_cal.feed_sample(bad_sample, 1100));
    CHECK(safe_cal.sample_count() == 0);

    for (int k = 0; k < 5; ++k) {
        safe_cal.feed_sample(resting_angry, 1000 + k * 100);
    }
    CHECK(safe_cal.feed_sample(resting_angry, 1600));
    CHECK(safe_cal.is_calibrated());

    // Non-finite logits in apply() must return finite values
    EmotionPrediction bad_apply = resting_angry;
    bad_apply.logits[0] = kNaN;
    bad_apply.probs[0] = kNaN;
    bad_apply.top_confidence = kNaN;
    auto applied_bad = safe_cal.apply(bad_apply);
    CHECK(std::isfinite(applied_bad.top_confidence));
    for (int i = 0; i < kNumEmotions; ++i) {
        CHECK(std::isfinite(applied_bad.logits[i]));
        CHECK(std::isfinite(applied_bad.probs[i]));
    }

    // Very negative logits (< -1e30f) still produce a valid normalized distribution
    EmotionPrediction deep_neg;
    deep_neg.logits.fill(-1e35f);
    auto applied_neg = safe_cal.apply(deep_neg);
    float psum = 0.0f;
    for (int i = 0; i < kNumEmotions; ++i) {
        CHECK(std::isfinite(applied_neg.probs[i]));
        psum += applied_neg.probs[i];
    }
    CHECK(std::abs(psum - 1.0f) < 1e-4f);

    // parse_emotion_list must validate tokens after "all"
    std::array<bool, kNumEmotions> mask2{};
    std::string err2;
    CHECK(!parse_emotion_list("all,NotAnEmotion", mask2, err2));
    CHECK(parse_emotion_list("all,Happiness", mask2, err2));
    for (bool b : mask2) CHECK(b);
    CHECK(!parse_emotion_list("", mask2, err2));

    // emotion_state_to_json sanitizes non-finite floats
    EmotionState nan_st = st;
    nan_st.confidence = kNaN;
    nan_st.valence = kInf;
    nan_st.arousal = -kInf;
    nan_st.face_box.x = kNaN;
    const std::string nan_json = emotion_state_to_json(nan_st);
    CHECK(nan_json.find("nan") == std::string::npos);
    CHECK(nan_json.find("inf") == std::string::npos);
    CHECK(nan_json.find("\"confidence\":0.0000") != std::string::npos);
}

void test_compute_emotion_roi_bounds() {
    // 7. compute_emotion_roi unit tests
    FaceBox f{};
    f.x1 = 100.0f;
    f.y1 = 100.0f;
    f.x2 = 200.0f;
    f.y2 = 240.0f;
    PixelRoi roi;
    roi = compute_emotion_roi(f, false, 640, 480);
    CHECK(roi.x1 == 100 && roi.y1 == 100 && roi.x2 == 200 && roi.y2 == 240);

    roi = compute_emotion_roi(f, true, 640, 480);
    CHECK(roi.x1 < 100 && roi.x2 > 200);
    CHECK(roi.y1 < 100 && roi.y2 < 240);
    CHECK(roi.x1 >= 0 && roi.x2 <= 640 && roi.y1 >= 0 && roi.y2 <= 480);

    // Non-finite face box stays safely within frame bounds
    FaceBox nan_f{};
    nan_f.x1 = std::numeric_limits<float>::quiet_NaN();
    nan_f.y1 = 10.0f;
    nan_f.x2 = 50.0f;
    nan_f.y2 = 60.0f;
    roi = compute_emotion_roi(nan_f, true, 640, 480);
    CHECK(roi.x1 == 0 && roi.y1 == 0 && roi.x2 == 640 && roi.y2 == 480);

    // Zero frame size safely returns zeroed box
    roi = compute_emotion_roi(f, true, 0, 0);
    CHECK(roi.x1 == 0 && roi.y1 == 0 && roi.x2 == 0 && roi.y2 == 0);
    roi = compute_emotion_roi(f, false, -10, 480);
    CHECK(roi.x1 == 0 && roi.y1 == 0 && roi.x2 == 0 && roi.y2 == 0);

    // Border clamping on all 4 edges (both SCRFD and RetinaFace)
    FaceBox top_left{-25.0f, -30.0f, 40.0f, 50.0f, 0.9f, false, {}};
    roi = compute_emotion_roi(top_left, true, 640, 480);
    CHECK(roi.x1 == 0 && roi.y1 == 0 && roi.x2 > roi.x1 && roi.x2 <= 640 && roi.y2 > roi.y1 && roi.y2 <= 480);
    roi = compute_emotion_roi(top_left, false, 640, 480);
    CHECK(roi.x1 == 0 && roi.y1 == 0 && roi.x2 == 40 && roi.y2 == 50);

    FaceBox bot_right{600.0f, 430.0f, 690.0f, 520.0f, 0.9f, false, {}};
    roi = compute_emotion_roi(bot_right, true, 640, 480);
    CHECK(roi.x1 >= 0 && roi.x1 < roi.x2 && roi.x2 == 640);
    CHECK(roi.y1 >= 0 && roi.y1 < roi.y2 && roi.y2 <= 480);
    roi = compute_emotion_roi(bot_right, false, 640, 480);
    CHECK(roi.x1 == 600 && roi.y1 == 430 && roi.x2 == 640 && roi.y2 == 480);

    // Degenerate box at far bottom-right pixel still yields valid >=1px ROI
    FaceBox tiny_corner{639.0f, 479.0f, 639.0f, 479.0f, 0.9f, false, {}};
    roi = compute_emotion_roi(tiny_corner, false, 640, 480);
    CHECK(roi.x1 == 639 && roi.y1 == 479 && roi.x2 == 640 && roi.y2 == 480);
    roi = compute_emotion_roi(tiny_corner, true, 640, 480);
    CHECK(roi.x1 >= 0 && roi.x1 < roi.x2 && roi.x2 <= 640 && roi.y1 >= 0 && roi.y1 < roi.y2 && roi.y2 <= 480);

    // Inf coordinate safely falls back to full frame
    FaceBox inf_f{0.0f, 0.0f, std::numeric_limits<float>::infinity(), 100.0f, 0.9f, false, {}};
    roi = compute_emotion_roi(inf_f, false, 640, 480);
    CHECK(roi.x1 == 0 && roi.y1 == 0 && roi.x2 == 640 && roi.y2 == 480);
}

void test_ema_smoothing_and_no_face_reset() {
    // 8. EMA smoothing (smooth_alpha > 0), update_no_face EMA reset & box invalidation
    const NormalizedBox box = make_default_box();

    TriggerConfig ema_cfg;
    ema_cfg.threshold = 0.70f;
    ema_cfg.hysteresis = 0.10f;
    ema_cfg.smooth_alpha = 0.50f;
    ema_cfg.hold_ms = 500;
    EmotionTrigger t(ema_cfg);

    // First frame initializes EMA directly (not blended with 0)
    EmotionPrediction p_low;
    p_low.probs[4] = 0.20f;
    p_low.has_va = true;
    p_low.valence = -0.20f;
    p_low.arousal = 0.10f;
    auto e0 = t.update(p_low, box, 1000);
    CHECK(!e0.visible);
    CHECK(std::abs(e0.confidence - 0.20f) < 1e-4f);
    CHECK(std::abs(e0.valence - (-0.20f)) < 1e-4f);
    CHECK(std::abs(e0.arousal - 0.10f) < 1e-4f);

    // Single high spike (0.90) blends to 0.5*0.20 + 0.5*0.90 = 0.55 < 0.70 -> suppressed!
    EmotionPrediction p_high;
    p_high.probs[4] = 0.90f;
    p_high.has_va = true;
    p_high.valence = 0.80f;
    p_high.arousal = 0.70f;
    auto e1 = t.update(p_high, box, 1033);
    CHECK(!e1.visible);
    CHECK(std::abs(e1.confidence - 0.55f) < 1e-4f);
    CHECK(std::abs(e1.valence - 0.30f) < 1e-4f);
    CHECK(std::abs(e1.arousal - 0.40f) < 1e-4f);

    // Second high frame blends to 0.5*0.55 + 0.5*0.90 = 0.725 >= 0.70 -> triggers!
    auto e2 = t.update(p_high, box, 1066);
    CHECK(e2.visible && e2.emotion == "Happiness");
    CHECK(std::abs(e2.confidence - 0.725f) < 1e-4f);
    CHECK(e2.face_box.valid);

    // update_no_face invalidates face_box & framed_box, holds during hold window, resets EMA
    auto nf1 = t.update_no_face(1200);
    CHECK(nf1.visible);
    CHECK(!nf1.face_box.valid && !nf1.framed_box.valid);
    CHECK(nf1.timestamp_ms == 1200 && nf1.seq == e2.seq + 1);

    // Hold expires at 1066 + 500 = 1566 -> hides and resets confidence to 0.0
    auto nf2 = t.update_no_face(1600);
    CHECK(!nf2.visible);
    CHECK(nf2.confidence == 0.0f);
    CHECK(!nf2.face_box.valid && !nf2.framed_box.valid);

    // Because update_no_face reset has_ema_, a single frame of 0.80 now triggers immediately (no stale EMA blend!)
    EmotionPrediction p_fresh;
    p_fresh.probs[7] = 0.80f; // Surprise
    auto e3 = t.update(p_fresh, box, 1650);
    CHECK(e3.visible && e3.emotion == "Surprise");
    CHECK(std::abs(e3.confidence - 0.80f) < 1e-4f);
}

void test_active_emotion_switching_and_hold_extension() {
    // 9. Active-emotion switching and hysteresis hold extension
    const EmotionPrediction happy = make_happy_pred();
    const NormalizedBox box = make_default_box();

    TriggerConfig sw_cfg;
    sw_cfg.threshold = 0.70f;
    sw_cfg.hysteresis = 0.10f; // release at 0.60
    sw_cfg.smooth_alpha = 0.0f;
    sw_cfg.hold_ms = 1000;
    EmotionTrigger t(sw_cfg);

    // Trigger Happiness at t=200 (hold_until = 1200)
    auto a0 = t.update(happy, box, 200);
    CHECK(a0.visible && a0.emotion == "Happiness");

    // At t=1000, Happiness confidence 0.65 (in [0.60, 0.70)) extends hold_until to max(1200, 1000 + 500) = 1500
    EmotionPrediction mid_happy;
    mid_happy.probs[4] = 0.65f;
    auto a1 = t.update(mid_happy, box, 1000);
    CHECK(a1.visible && a1.emotion == "Happiness" && std::abs(a1.confidence - 0.65f) < 1e-4f);

    // At t=1350 (past original 1200, before extended 1500), low prob still stays visible!
    EmotionPrediction low_p;
    low_p.probs[4] = 0.15f;
    auto a2 = t.update(low_p, box, 1350);
    CHECK(a2.visible && a2.emotion == "Happiness" && std::abs(a2.confidence - 0.15f) < 1e-4f);

    // While Happiness is still visible at t=1400, Surprise >= 0.70 switches active emotion immediately
    EmotionPrediction surprise;
    surprise.probs[7] = 0.88f;
    auto a3 = t.update(surprise, box, 1400);
    CHECK(a3.visible && a3.emotion == "Surprise" && a3.emoji == "😲");
    CHECK(std::abs(a3.confidence - 0.88f) < 1e-4f);

    // New hold_until = 1400 + 1000 = 2400 -> held at 2300, hidden at 2450
    auto a4 = t.update(low_p, box, 2300);
    CHECK(a4.visible && a4.emotion == "Surprise");
    auto a5 = t.update(low_p, box, 2450);
    CHECK(!a5.visible);
}

void test_parse_emotion_list_edge_cases() {
    // 10. parse_emotion_list edge cases (all, all+bad, empty, commas-only, mixed-case, out preservation)
    std::array<bool, kNumEmotions> mask{};
    mask.fill(false);
    mask[4] = true;
    const auto saved_mask = mask;
    std::string e;

    // Invalid inputs must return false AND preserve `mask` untouched
    CHECK(!parse_emotion_list("", mask, e) && mask == saved_mask);
    CHECK(!parse_emotion_list(",,, ,  ,", mask, e) && mask == saved_mask);
    CHECK(!parse_emotion_list("all,BadName", mask, e) && mask == saved_mask);
    CHECK(!parse_emotion_list("Happiness,BadName", mask, e) && mask == saved_mask);

    // Valid edge cases: "all", mixed-case, whitespace, leading/trailing commas, duplicates
    CHECK(parse_emotion_list("all", mask, e));
    for (bool b : mask) CHECK(b);

    CHECK(parse_emotion_list("  aLl  ", mask, e));
    for (bool b : mask) CHECK(b);

    CHECK(parse_emotion_list(", hApPiNeSs , sUrPrIsE , happiness ,", mask, e));
    CHECK(mask[4] && mask[7]);
    CHECK(!mask[0] && !mask[1] && !mask[2] && !mask[3] && !mask[5] && !mask[6]);
}

void test_calibrator_reset_min_samples_and_extreme_logits() {
    // 11. NeutralCalibrator::reset(), <5 sample minimum gate, and extreme negative/asymmetric logits
    const EmotionPrediction resting_angry = make_resting_angry_pred();
    NeutralCalibrator cal(500, 2.5f);
    // feed_sample while NOT calibrating returns false
    CHECK(!cal.feed_sample(resting_angry, 1000));
    CHECK(!cal.is_calibrated() && cal.sample_count() == 0);

    // Uncalibrated apply() returns input untouched
    const auto uncal_out = cal.apply(resting_angry);
    for (int i = 0; i < kNumEmotions; ++i) {
        CHECK(uncal_out.logits[i] == resting_angry.logits[i]);
    }

    // Start calibration: <5 samples MUST NOT finish even well past duration_ms (500ms)
    cal.start(1000);
    CHECK(cal.is_calibrating() && !cal.is_calibrated());
    CHECK(!cal.feed_sample(resting_angry, 1000));
    CHECK(!cal.feed_sample(resting_angry, 1200));
    CHECK(!cal.feed_sample(resting_angry, 1500));
    CHECK(!cal.feed_sample(resting_angry, 3000)); // 2000ms elapsed, still only 4 samples!
    CHECK(cal.is_calibrating() && !cal.is_calibrated() && cal.sample_count() == 4);

    // Non-finite samples (NaN, +Inf, -Inf) rejected without incrementing count
    EmotionPrediction neg_inf_sample = resting_angry;
    neg_inf_sample.logits[7] = -std::numeric_limits<float>::infinity();
    CHECK(!cal.feed_sample(neg_inf_sample, 3100));
    CHECK(cal.sample_count() == 4);

    // 5th valid sample completes calibration
    CHECK(cal.feed_sample(resting_angry, 3200));
    CHECK(!cal.is_calibrating() && cal.is_calibrated() && cal.sample_count() == 5);

    // A face that turns up late still gets the full duration of samples
    NeutralCalibrator late(500, 2.5f);
    late.start(1000);
    for (int k = 0; k < 10; ++k) {
        CHECK(!late.feed_sample(resting_angry, 9000 + k * 50));
    }
    CHECK(late.feed_sample(resting_angry, 9500));

    // Extreme negative asymmetric logits (< -1e30f) produce finite normalized softmax
    EmotionPrediction asym_neg;
    asym_neg.logits.fill(-1e35f);
    asym_neg.logits[4] = -1e35f;
    const auto asym_res = cal.apply(asym_neg);
    float psum = 0.0f;
    for (int i = 0; i < kNumEmotions; ++i) {
        CHECK(std::isfinite(asym_res.logits[i]));
        CHECK(std::isfinite(asym_res.probs[i]) && asym_res.probs[i] >= 0.0f);
        psum += asym_res.probs[i];
    }
    CHECK(std::abs(psum - 1.0f) < 1e-4f);

    // reset() clears calibrated state, sample count, baseline, and makes apply() pass-through again
    cal.reset();
    CHECK(!cal.is_calibrating() && !cal.is_calibrated());
    CHECK(cal.sample_count() == 0);
    for (float b : cal.baseline()) CHECK(b == 0.0f);
    const auto post_reset = cal.apply(resting_angry);
    for (int i = 0; i < kNumEmotions; ++i) {
        CHECK(post_reset.logits[i] == resting_angry.logits[i]);
    }

    // reset() mid-calibration cancels calibration cleanly
    cal.start(5000);
    CHECK(!cal.feed_sample(resting_angry, 5100));
    CHECK(cal.is_calibrating() && cal.sample_count() == 1);
    cal.reset();
    CHECK(!cal.is_calibrating() && !cal.is_calibrated() && cal.sample_count() == 0);
}

void test_hidden_state_sync_clamps_saturation_and_escaping() {
    // 12. Hidden-state synchronization, upper-bound clamping, INT64_MAX saturation, and JSON escaping
    const EmotionPrediction happy = make_happy_pred();
    const EmotionPrediction neutral = make_neutral_pred();
    const EmotionPrediction resting_angry = make_resting_angry_pred();
    const NormalizedBox box = make_default_box();

    TriggerConfig cfg_sync;
    cfg_sync.threshold = 0.70f;
    cfg_sync.hysteresis = 0.10f;
    cfg_sync.smooth_alpha = 0.0f;
    cfg_sync.hold_ms = 500;
    EmotionTrigger trig_sync(cfg_sync);

    // Initial below-threshold Sadness -> hidden, but emotion/emoji/index match Sadness (6)
    EmotionPrediction mild_sad;
    mild_sad.probs[6] = 0.45f; // Sadness
    auto hs0 = trig_sync.update(mild_sad, box, 100);
    CHECK(!hs0.visible);
    CHECK(hs0.emotion_index == 6 && hs0.emotion == "Sadness" && hs0.emoji == "😢");
    CHECK(std::abs(hs0.confidence - 0.45f) < 1e-5f);

    // Trigger Happiness (4), then expire hold while Surprise (7) is best below-threshold
    auto hs1 = trig_sync.update(happy, box, 200);
    CHECK(hs1.visible && hs1.emotion_index == 4 && hs1.emotion == "Happiness");
    EmotionPrediction mild_surp;
    mild_surp.probs[7] = 0.42f; // Surprise
    auto hs2 = trig_sync.update(mild_surp, box, 900); // > 200 + 500
    CHECK(!hs2.visible);
    CHECK(hs2.emotion_index == 7 && hs2.emotion == "Surprise" && hs2.emoji == "😲");
    CHECK(std::abs(hs2.confidence - 0.42f) < 1e-5f);

    // No enabled emotion with positive confidence (Neutral-only) -> resets to Neutral / 0.0f
    auto hs3 = trig_sync.update(neutral, box, 1000);
    CHECK(!hs3.visible);
    CHECK(hs3.emotion_index == 5 && hs3.emotion == "Neutral" && hs3.emoji == "😐");
    CHECK(hs3.confidence == 0.0f);

    // update_no_face after expiry resets emotion/emoji/index to Neutral / 0.0f
    auto hs4 = trig_sync.update(happy, box, 1200);
    CHECK(hs4.visible && hs4.emotion == "Happiness");
    auto hs5 = trig_sync.update_no_face(1900);
    CHECK(!hs5.visible);
    CHECK(hs5.emotion_index == 5 && hs5.emotion == "Neutral" && hs5.emoji == "😐" && hs5.confidence == 0.0f);

    // Saturated int64 addition near INT64_MAX & hold_ms clamped <= 600000
    TriggerConfig cfg_huge;
    cfg_huge.threshold = 0.65f;
    cfg_huge.hold_ms = std::numeric_limits<int64_t>::max();
    cfg_huge.smooth_alpha = 0.0f;
    EmotionTrigger trig_huge(cfg_huge);
    const int64_t near_max = std::numeric_limits<int64_t>::max() - 10;
    auto sh = trig_huge.update(happy, box, near_max);
    CHECK(sh.visible && sh.emotion == "Happiness");
    EmotionPrediction mild_h;
    mild_h.probs[4] = 0.60f;
    auto sh2 = trig_huge.update(mild_h, box, near_max);
    CHECK(sh2.visible);
    auto sh3 = trig_huge.update_no_face(near_max);
    CHECK(sh3.visible);

    // NaN / Inf EmotionPrediction fed directly into EmotionTrigger::update (smooth_alpha == 0 and > 0)
    {
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();
        EmotionPrediction bad_pred{};
        bad_pred.probs.fill(kNaN);
        bad_pred.probs[4] = kInf;
        bad_pred.probs[7] = -kInf;
        bad_pred.has_va = true;
        bad_pred.valence = kNaN;
        bad_pred.arousal = kInf;

        for (float alpha : {0.0f, 0.5f}) {
            TriggerConfig ncfg;
            ncfg.threshold = 0.70f;
            ncfg.smooth_alpha = alpha;
            EmotionTrigger nt(ncfg);
            auto s_bad = nt.update(bad_pred, box, 1000);
            CHECK(!s_bad.visible);
            CHECK(std::isfinite(s_bad.confidence) && s_bad.confidence == 0.0f);
            CHECK(std::isfinite(s_bad.valence) && s_bad.valence == 0.0f);
            CHECK(std::isfinite(s_bad.arousal) && s_bad.arousal == 0.0f);
            CHECK(s_bad.emotion_index == 5 && s_bad.emotion == "Neutral");

            auto s_rec = nt.update(happy, box, 1033);
            CHECK(std::isfinite(s_rec.confidence) && std::isfinite(s_rec.valence) && std::isfinite(s_rec.arousal));
            if (alpha == 0.0f) {
                CHECK(s_rec.visible && s_rec.emotion == "Happiness");
            }
        }
    }

    // All-disabled emotion mask never triggers and stays consistent on Neutral / 0.0f
    {
        TriggerConfig off_mask;
        off_mask.enabled.fill(false);
        off_mask.threshold = 0.50f;
        off_mask.smooth_alpha = 0.0f;
        EmotionTrigger t_off(off_mask);
        auto s_off = t_off.update(happy, box, 1000);
        CHECK(!s_off.visible);
        CHECK(s_off.emotion_index == 5 && s_off.emotion == "Neutral" && s_off.emoji == "😐");
        CHECK(s_off.confidence == 0.0f);
    }

    // NeutralCalibrator clamps duration_ms to [200, 60000]
    NeutralCalibrator cal_cap(std::numeric_limits<int64_t>::max(), 2.5f);
    cal_cap.start(1000);
    for (int k = 0; k < 4; ++k) {
        CHECK(!cal_cap.feed_sample(resting_angry, 1000 + k * 1000));
    }
    CHECK(!cal_cap.feed_sample(resting_angry, 60999)); // 59999ms < 60000ms
    CHECK(cal_cap.feed_sample(resting_angry, 61000));  // 60000ms >= 60000ms -> completes!
    CHECK(cal_cap.is_calibrated());

    // emotion_state_to_json escapes quotes, backslashes, newlines, and control bytes
    EmotionState esc_st{};
    esc_st.emotion = "Bad\"Name\\Here\n\t\x05";
    esc_st.emoji = "😄\r";
    const std::string ej = emotion_state_to_json(esc_st);
    CHECK(ej.find("\"emotion\":\"Bad\\\"Name\\\\Here\\n\\t\\u0005\"") != std::string::npos);
    CHECK(ej.find("\"emoji\":\"😄\\r\"") != std::string::npos);
}

void test_calibrator_live_recalibration_and_int64_spans() {
    // 13. NeutralCalibrator live recalibration, constructor clamps, and wide int64 UBSan timestamp spans
    constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
    constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
    const EmotionPrediction happy = make_happy_pred();
    const EmotionPrediction neutral = make_neutral_pred();
    const NormalizedBox box = make_default_box();

    NeutralCalibrator live_cal(300, 2.5f);
    EmotionPrediction base_a{};
    base_a.logits = {3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    live_cal.start(1000);
    for (int k = 0; k < 4; ++k) {
        CHECK(!live_cal.feed_sample(base_a, 1000 + k * 50));
    }
    CHECK(live_cal.feed_sample(base_a, 1350));
    CHECK(live_cal.is_calibrated() && !live_cal.is_calibrating());
    CHECK(std::abs(live_cal.baseline()[0] - 3.0f) < 1e-4f);

    EmotionPrediction base_b{};
    base_b.logits = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f, 0.0f};
    live_cal.start(2000);
    CHECK(live_cal.is_calibrating() && live_cal.is_calibrated() && live_cal.sample_count() == 0);
    auto mid_apply = live_cal.apply(base_a);
    CHECK(mid_apply.top_index == 5);
    for (int k = 0; k < 4; ++k) {
        CHECK(!live_cal.feed_sample(base_b, 2000 + k * 50));
    }
    CHECK(live_cal.feed_sample(base_b, 2350));
    CHECK(!live_cal.is_calibrating() && live_cal.is_calibrated());
    CHECK(std::abs(live_cal.baseline()[0]) < 1e-4f);
    CHECK(std::abs(live_cal.baseline()[6] - 4.0f) < 1e-4f);
    auto post_recal = live_cal.apply(base_b);
    CHECK(post_recal.top_index == 5 && post_recal.probs[5] > 0.55f);

    // Constructor clamps: duration_ms clamped >= 200; neutral_bias clamped to [0.0, 6.0]
    NeutralCalibrator cal_min_dur(0, -5.0f);
    cal_min_dur.start(1000);
    EmotionPrediction zero_logits{};
    for (int k = 0; k < 4; ++k) {
        CHECK(!cal_min_dur.feed_sample(zero_logits, 1000 + k * 40));
    }
    CHECK(!cal_min_dur.feed_sample(zero_logits, 1199));
    CHECK(cal_min_dur.feed_sample(zero_logits, 1200));
    auto uniform_out = cal_min_dur.apply(zero_logits);
    CHECK(std::abs(uniform_out.probs[5] - 0.125f) < 1e-4f);

    NeutralCalibrator cal_max_bias(200, 100.0f);
    cal_max_bias.start(1000);
    for (int k = 0; k < 4; ++k) {
        CHECK(!cal_max_bias.feed_sample(zero_logits, 1000 + k * 40));
    }
    CHECK(cal_max_bias.feed_sample(zero_logits, 1250));
    auto max_bias_out = cal_max_bias.apply(zero_logits);
    const float expected_max_p = std::exp(6.0f) / (std::exp(6.0f) + 7.0f);
    CHECK(std::abs(max_bias_out.probs[5] - expected_max_p) < 1e-4f);

    // Wide signed int64 timestamp spans (no signed subtraction UB under UBSan)
    NeutralCalibrator cal_span(200, 2.5f);
    cal_span.start(kI64Min);
    for (int k = 0; k < 4; ++k) {
        CHECK(!cal_span.feed_sample(zero_logits, kI64Min + k * 10));
    }
    CHECK(cal_span.feed_sample(zero_logits, kI64Max));
    CHECK(cal_span.is_calibrated());

    NeutralCalibrator cal_back(200, 2.5f);
    cal_back.start(kI64Max);
    for (int k = 0; k < 6; ++k) {
        CHECK(!cal_back.feed_sample(zero_logits, kI64Min + k));
    }
    CHECK(cal_back.is_calibrating() && !cal_back.is_calibrated() && cal_back.sample_count() == 0);

    // Pre-start timestamps rejected on initial calibration and live recalibration
    {
        NeutralCalibrator cal_pre(300, 2.5f);
        cal_pre.start(2000);
        EmotionPrediction skewed{};
        skewed.logits = {250.0f, -250.0f, 125.0f, -125.0f, 80.0f, -80.0f, 40.0f, -40.0f};
        for (int64_t pre_ts : {int64_t{-1000}, int64_t{0}, int64_t{1500}, int64_t{1999}}) {
            CHECK(!cal_pre.feed_sample(skewed, pre_ts));
            CHECK(cal_pre.sample_count() == 0);
            CHECK(cal_pre.is_calibrating() && !cal_pre.is_calibrated());
            for (float b : cal_pre.baseline()) {
                CHECK(b == 0.0f);
            }
        }
        for (int k = 0; k < 4; ++k) {
            CHECK(!cal_pre.feed_sample(base_a, 2000 + k * 50));
        }
        CHECK(cal_pre.feed_sample(base_a, 2300));
        CHECK(cal_pre.is_calibrated() && cal_pre.sample_count() == 5);
        for (int i = 0; i < kNumEmotions; ++i) {
            CHECK(std::abs(cal_pre.baseline()[i] - base_a.logits[i]) < 1e-5f);
        }

        cal_pre.start(4000);
        CHECK(!cal_pre.feed_sample(skewed, 3999));
        CHECK(!cal_pre.feed_sample(skewed, 3000));
        CHECK(cal_pre.sample_count() == 0);
        for (int i = 0; i < kNumEmotions; ++i) {
            CHECK(std::abs(cal_pre.baseline()[i] - base_a.logits[i]) < 1e-5f);
        }
        for (int k = 0; k < 4; ++k) {
            CHECK(!cal_pre.feed_sample(base_b, 4000 + k * 50));
        }
        CHECK(cal_pre.feed_sample(base_b, 4300));
        CHECK(cal_pre.sample_count() == 5);
        for (int i = 0; i < kNumEmotions; ++i) {
            CHECK(std::abs(cal_pre.baseline()[i] - base_b.logits[i]) < 1e-5f);
        }
    }

    // EmotionTrigger wide int64 spans
    TriggerConfig span_cfg;
    span_cfg.threshold = 0.70f;
    span_cfg.hold_ms = 500;
    span_cfg.smooth_alpha = 0.0f;
    EmotionTrigger span_trig(span_cfg);
    auto st_min = span_trig.update(happy, box, kI64Min);
    CHECK(st_min.visible);
    auto st_max = span_trig.update(neutral, box, kI64Max);
    CHECK(!st_max.visible);
    auto st_nf = span_trig.update_no_face(kI64Min);
    CHECK(!st_nf.visible);
}

void test_no_face_va_clearing_clear_active_and_getters() {
    // 14. update_no_face valence/arousal clearing, clear_active(), and clamped config getters
    const EmotionPrediction happy = make_happy_pred();
    const NormalizedBox box = make_default_box();

    TriggerConfig cfg_va;
    cfg_va.threshold = 0.65f;
    cfg_va.hysteresis = 0.10f;
    cfg_va.smooth_alpha = 0.50f;
    cfg_va.hold_ms = 500;
    EmotionTrigger trig_va(cfg_va);

    // Verify clamped config getters on EmotionTrigger and NeutralCalibrator
    {
        TriggerConfig extreme_tc;
        extreme_tc.threshold = 0.0f;
        extreme_tc.hysteresis = 5.0f;
        extreme_tc.smooth_alpha = 2.0f;
        extreme_tc.hold_ms = -10;
        EmotionTrigger clamped_t(extreme_tc);
        CHECK(std::abs(clamped_t.config().threshold - 0.01f) < 1e-6f);
        CHECK(clamped_t.config().hysteresis <= clamped_t.config().threshold * 0.9f + 1e-6f);
        CHECK(std::abs(clamped_t.config().smooth_alpha - 0.95f) < 1e-6f);
        CHECK(clamped_t.config().hold_ms == 0);

        NeutralCalibrator clamped_cal(50, 12.0f);
        CHECK(clamped_cal.duration_ms() == 200);
        CHECK(std::abs(clamped_cal.neutral_bias() - 6.0f) < 1e-6f);
    }

    auto s_on = trig_va.update(happy, box, 1000);
    CHECK(s_on.visible && std::abs(s_on.valence - 0.75f) < 1e-5f && std::abs(s_on.arousal - 0.40f) < 1e-5f);

    auto s_hold = trig_va.update_no_face(1200);
    CHECK(s_hold.visible && std::abs(s_hold.valence - 0.75f) < 1e-5f && std::abs(s_hold.arousal - 0.40f) < 1e-5f);

    auto s_exp = trig_va.update_no_face(1600);
    CHECK(!s_exp.visible);
    CHECK(s_exp.valence == 0.0f && s_exp.arousal == 0.0f);
    CHECK(s_exp.confidence == 0.0f && s_exp.emotion_index == 5);

    EmotionPrediction mild_va{};
    mild_va.probs[4] = 0.25f;
    mild_va.has_va = true;
    mild_va.valence = -0.60f;
    mild_va.arousal = 0.85f;
    auto s_sub = trig_va.update(mild_va, box, 1700);
    CHECK(!s_sub.visible && std::abs(s_sub.valence - (-0.60f)) < 1e-5f);
    auto s_sub_nf = trig_va.update_no_face(1733);
    CHECK(!s_sub_nf.visible && s_sub_nf.valence == 0.0f && s_sub_nf.arousal == 0.0f);

    auto s_act = trig_va.update(happy, box, 2000);
    CHECK(s_act.visible && s_act.face_box.valid && s_act.valence > 0.5f);
    const uint64_t seq_before = s_act.seq;
    trig_va.clear_active();
    const auto& st_cleared = trig_va.state();
    CHECK(!st_cleared.visible);
    CHECK(st_cleared.emotion_index == 5 && st_cleared.emotion == "Neutral" && st_cleared.emoji == "😐");
    CHECK(st_cleared.confidence == 0.0f && st_cleared.valence == 0.0f && st_cleared.arousal == 0.0f);
    CHECK(!st_cleared.face_box.valid && !st_cleared.framed_box.valid);
    CHECK(st_cleared.seq == seq_before);

    auto s_after_clear_nf = trig_va.update_no_face(2100);
    CHECK(!s_after_clear_nf.visible && s_after_clear_nf.seq == seq_before + 1);

    EmotionPrediction low_p{};
    low_p.probs[4] = 0.20f;
    low_p.has_va = true;
    low_p.valence = 0.10f;
    low_p.arousal = -0.10f;
    auto s_fresh = trig_va.update(low_p, box, 2133);
    CHECK(!s_fresh.visible && std::abs(s_fresh.confidence - 0.20f) < 1e-5f);
    CHECK(std::abs(s_fresh.valence - 0.10f) < 1e-5f && std::abs(s_fresh.arousal - (-0.10f)) < 1e-5f);
    CHECK(s_fresh.seq == seq_before + 2);
}

void test_config_clamps_include_neutral_zero_bounds_and_roi_extremes() {
    // 15. TriggerConfig clamps, Neutral enabled (--include-neutral),
    //     hold_ms==0 / hysteresis==0 exact boundaries, and compute_emotion_roi 1x1 / inverted / +/-3e38f
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const NormalizedBox box = make_default_box();

    // (a) TriggerConfig constructor clamps (low, high, proportional hysteresis cap, NaN/Inf defaults)
    {
        TriggerConfig lo;
        lo.threshold = -1.0f;
        lo.hysteresis = -0.5f;
        lo.smooth_alpha = -0.2f;
        lo.hold_ms = -500;
        EmotionTrigger t_lo(lo);
        CHECK(std::abs(t_lo.config().threshold - 0.01f) < 1e-6f);
        CHECK(t_lo.config().hysteresis == 0.0f);
        CHECK(t_lo.config().smooth_alpha == 0.0f);
        CHECK(t_lo.config().hold_ms == 0);

        TriggerConfig hi;
        hi.threshold = 5.0f;
        hi.hysteresis = 5.0f;
        hi.smooth_alpha = 5.0f;
        hi.hold_ms = 9999999;
        EmotionTrigger t_hi(hi);
        CHECK(std::abs(t_hi.config().threshold - 0.99f) < 1e-6f);
        CHECK(std::abs(t_hi.config().hysteresis - (0.99f * 0.9f)) < 1e-5f);
        CHECK(std::abs(t_hi.config().smooth_alpha - 0.95f) < 1e-6f);
        CHECK(t_hi.config().hold_ms == 600000);

        TriggerConfig bad;
        bad.threshold = kNaN;
        bad.hysteresis = kNaN;
        bad.smooth_alpha = kInf;
        EmotionTrigger t_bad(bad);
        CHECK(std::abs(t_bad.config().threshold - 0.65f) < 1e-6f);
        CHECK(std::abs(t_bad.config().hysteresis - 0.10f) < 1e-6f);
        CHECK(std::abs(t_bad.config().smooth_alpha - 0.45f) < 1e-6f);
    }

    // (b) Neutral enabled (--include-neutral) triggers, holds, and releases cleanly
    {
        TriggerConfig neu_cfg;
        neu_cfg.enabled[5] = true;
        neu_cfg.threshold = 0.70f;
        neu_cfg.hysteresis = 0.10f;
        neu_cfg.smooth_alpha = 0.0f;
        neu_cfg.hold_ms = 600;
        EmotionTrigger t_neu(neu_cfg);

        EmotionPrediction p_neu{};
        p_neu.probs[5] = 0.85f;
        auto sn1 = t_neu.update(p_neu, box, 1000);
        CHECK(sn1.visible && sn1.emotion_index == 5 && sn1.emotion == "Neutral" && sn1.emoji == "😐");
        CHECK(std::abs(sn1.confidence - 0.85f) < 1e-5f);

        EmotionPrediction p_neu_mid{};
        p_neu_mid.probs[5] = 0.65f;
        auto sn2 = t_neu.update(p_neu_mid, box, 1200);
        CHECK(sn2.visible && sn2.emotion_index == 5 && std::abs(sn2.confidence - 0.65f) < 1e-5f);

        EmotionPrediction p_low{};
        p_low.probs[5] = 0.20f;
        auto sn3 = t_neu.update(p_low, box, 2200);
        CHECK(!sn3.visible);
    }

    // (c) hold_ms == 0 and hysteresis == 0 exact boundaries
    {
        TriggerConfig zcfg;
        zcfg.threshold = 0.70f;
        zcfg.hysteresis = 0.0f;
        zcfg.smooth_alpha = 0.0f;
        zcfg.hold_ms = 0;
        EmotionTrigger tz(zcfg);

        EmotionPrediction p_just_below{};
        p_just_below.probs[4] = 0.6999f;
        CHECK(!tz.update(p_just_below, box, 1000).visible);

        EmotionPrediction p_exact{};
        p_exact.probs[4] = 0.70f;
        auto z_on = tz.update(p_exact, box, 1010);
        CHECK(z_on.visible && z_on.emotion == "Happiness");

        auto z_off = tz.update(p_just_below, box, 1011);
        CHECK(!z_off.visible);

        CHECK(tz.update(p_exact, box, 1020).visible);
        CHECK(!tz.update_no_face(1020).visible);

        TriggerConfig h500_cfg = zcfg;
        h500_cfg.hold_ms = 500;
        EmotionTrigger th500(h500_cfg);
        CHECK(th500.update(p_exact, box, 2000).visible);
        CHECK(th500.update(p_just_below, box, 2499).visible);
        CHECK(!th500.update(p_just_below, box, 2500).visible);

        TriggerConfig h0_hyst = zcfg;
        h0_hyst.hysteresis = 0.10f;
        EmotionTrigger th0(h0_hyst);
        CHECK(th0.update(p_exact, box, 3000).visible);
        EmotionPrediction p_rel_exact{};
        p_rel_exact.probs[4] = 0.60f;
        CHECK(th0.update(p_rel_exact, box, 3010).visible);
        EmotionPrediction p_rel_below{};
        p_rel_below.probs[4] = 0.599f;
        CHECK(!th0.update(p_rel_below, box, 3020).visible);
    }

    // (d) compute_emotion_roi: 1x1 frame, inverted boxes, and +/-3e38f extreme coordinates
    {
        PixelRoi roi;

        for (bool is_scrfd : {false, true}) {
            for (const FaceBox& fb : {
                     FaceBox{0.0f, 0.0f, 1.0f, 1.0f, 0.9f, false, {}},
                     FaceBox{-50.0f, -50.0f, 50.0f, 50.0f, 0.9f, false, {}},
                     FaceBox{10.0f, 10.0f, 20.0f, 20.0f, 0.9f, false, {}},
                 }) {
                roi = compute_emotion_roi(fb, is_scrfd, 1, 1);
                CHECK(roi.x1 == 0 && roi.y1 == 0 && roi.x2 == 1 && roi.y2 == 1);
            }
        }

        for (bool is_scrfd : {false, true}) {
            for (const FaceBox& inv : {
                     FaceBox{300.0f, 300.0f, 100.0f, 100.0f, 0.9f, false, {}},
                     FaceBox{640.0f, 480.0f, 0.0f, 0.0f, 0.9f, false, {}},
                 }) {
                roi = compute_emotion_roi(inv, is_scrfd, 640, 480);
                CHECK(roi.x1 >= 0 && roi.x1 < roi.x2 && roi.x2 <= 640);
                CHECK(roi.y1 >= 0 && roi.y1 < roi.y2 && roi.y2 <= 480);
            }
        }

        for (bool is_scrfd : {false, true}) {
            for (const FaceBox& huge : {
                     FaceBox{-3e38f, -3e38f, 3e38f, 3e38f, 0.9f, false, {}},
                     FaceBox{3e38f, 3e38f, 3e38f, 3e38f, 0.9f, false, {}},
                     FaceBox{-3e38f, -3e38f, -3e38f, -3e38f, 0.9f, false, {}},
                     FaceBox{3e38f, -3e38f, -3e38f, 3e38f, 0.9f, false, {}},
                 }) {
                roi = compute_emotion_roi(huge, is_scrfd, 640, 480);
                CHECK(roi.x1 >= 0 && roi.x1 < roi.x2 && roi.x2 <= 640);
                CHECK(roi.y1 >= 0 && roi.y1 < roi.y2 && roi.y2 <= 480);
            }
        }
    }
}

void test_monotonic_hold_and_overflow_safe_roi() {
    // 16. Monotonic hold & backwards-timestamp rejection + overflow-safe ROI midpoint
    const EmotionPrediction happy = make_happy_pred();
    const EmotionPrediction neutral = make_neutral_pred();
    const NormalizedBox box = make_default_box();
    const NormalizedBox alt_box{true, 0.80f, 0.25f, 0.15f, 0.20f};

    TriggerConfig bcfg;
    bcfg.threshold = 0.70f;
    bcfg.hysteresis = 0.10f;
    bcfg.smooth_alpha = 0.0f;
    bcfg.hold_ms = 1000;
    EmotionTrigger bt(bcfg);

    // Trigger at t=5000 -> hold_until_ms_ = 6000
    auto b1 = bt.update(happy, box, 5000);
    CHECK(b1.visible && b1.emotion == "Happiness");
    CHECK(b1.timestamp_ms == 5000 && b1.seq == 1 && b1.face_box.valid);

    // Backwards re-trigger at t=1000 MUST be ignored: preserves hold_until_ms_==6000,
    // monotonic timestamp_ms, unchanged seq, confidence, and face_box
    auto b2 = bt.update(happy, alt_box, 1000);
    check_state_identical(b2, b1);

    // Backwards hysteresis update & update_no_face at earlier timestamps are also ignored completely
    EmotionPrediction mild_h{};
    mild_h.probs[4] = 0.65f;
    auto b2_hyst = bt.update(mild_h, alt_box, 1200);
    check_state_identical(b2_hyst, b1);
    auto b2_nf = bt.update_no_face(1500);
    check_state_identical(b2_nf, b1);

    // At t=5500 (< 6000) with neutral prediction and t=5999 with no face, emotion MUST STILL be held visible
    auto b3 = bt.update(neutral, box, 5500);
    CHECK(b3.visible && b3.emotion == "Happiness" && b3.timestamp_ms == 5500 && b3.seq == 2);
    auto b3_nf = bt.update_no_face(5999);
    CHECK(b3_nf.visible && b3_nf.emotion == "Happiness" && b3_nf.timestamp_ms == 5999 && b3_nf.seq == 3);

    // At t=6000 (>= 6000), hold expires cleanly
    auto b4 = bt.update(neutral, box, 6000);
    CHECK(!b4.visible && b4.timestamp_ms == 6000 && b4.seq == 4);

    // Negative initial timestamp must NOT be pinned to hold_until_ms_ == 0 and still enforces monotonic watermark
    EmotionTrigger neg_bt(bcfg);
    auto nb1 = neg_bt.update(happy, box, -10000);
    CHECK(nb1.visible && nb1.emotion == "Happiness" && nb1.timestamp_ms == -10000 && nb1.seq == 1);
    check_state_identical(neg_bt.update(neutral, alt_box, -10001), nb1);
    check_state_identical(neg_bt.update_no_face(-10001), nb1);
    // Hold ends at -10000 + 1000 = -9000
    CHECK(neg_bt.update(neutral, box, -9001).visible);
    CHECK(!neg_bt.update(neutral, box, -9000).visible);

    // compute_emotion_roi with both endpoints >= 2e38f (or <= -2e38f) where (x1 + x2) overflows
    // float32 while overflow-safe midpoints stay finite and strictly clamped in-bounds.
    PixelRoi roi;
    for (bool is_scrfd : {false, true}) {
        for (const FaceBox& fb : {
                 FaceBox{2.5e38f, 100.0f, 3.0e38f, 300.0f, 0.9f, false, {}},
                 FaceBox{2.0e38f, 2.0e38f, 3.0e38f, 3.0e38f, 0.9f, false, {}},
                 FaceBox{-3.0e38f, -3.0e38f, -2.0e38f, -2.0e38f, 0.9f, false, {}},
             }) {
            roi = compute_emotion_roi(fb, is_scrfd, 640, 480);
            CHECK(roi.x1 >= 0 && roi.x1 < roi.x2 && roi.x2 <= 640);
            CHECK(roi.y1 >= 0 && roi.y1 < roi.y2 && roi.y2 <= 480);
        }
    }
}

void test_calibrator_overflow_va_sanitization_ties_and_isolation() {
    // 17. Calibrator float32 overflow clamping, NaN-fallback/VA sanitization, tie-breaking,
    //     0.01f release_thres floor, and cross-emotion hysteresis isolation
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const EmotionPrediction happy = make_happy_pred();
    const NormalizedBox box = make_default_box();

    // (a) +/-3e38f float32 overflow clamping to FLT_MAX / lowest() in NeutralCalibrator::apply()
    {
        NeutralCalibrator ov_cal(200, 2.5f);
        ov_cal.start(1000);
        EmotionPrediction base_ov{};
        base_ov.logits.fill(0.0f);
        base_ov.logits[0] = -3.0e38f;
        base_ov.logits[1] = +3.0e38f;
        for (int k = 0; k < 4; ++k) {
            CHECK(!ov_cal.feed_sample(base_ov, 1000 + k * 40));
        }
        CHECK(ov_cal.feed_sample(base_ov, 1250));
        CHECK(ov_cal.is_calibrated());

        EmotionPrediction extreme_pred{};
        extreme_pred.logits.fill(0.0f);
        extreme_pred.logits[0] = +3.0e38f; // +3e38 - (-3e38) = +6e38 -> FLT_MAX
        extreme_pred.logits[1] = -3.0e38f; // -3e38 - (+3e38) = -6e38 -> lowest()
        const auto ov_out = ov_cal.apply(extreme_pred);
        CHECK(ov_out.logits[0] == std::numeric_limits<float>::max());
        CHECK(ov_out.logits[1] == std::numeric_limits<float>::lowest());
        float psum = 0.0f;
        for (int i = 0; i < kNumEmotions; ++i) {
            CHECK(std::isfinite(ov_out.logits[i]));
            CHECK(std::isfinite(ov_out.probs[i]) && ov_out.probs[i] >= 0.0f);
            psum += ov_out.probs[i];
        }
        CHECK(std::abs(psum - 1.0f) < 1e-4f);
        CHECK(ov_out.top_index == 0);
        CHECK(std::abs(ov_out.probs[0] - 1.0f) < 1e-5f);
    }

    // (b) NaN-fallback top_index/probs/VA sanitization and normal calibrated-path VA sanitization
    {
        NeutralCalibrator va_cal(200, 2.5f);
        va_cal.start(1000);
        EmotionPrediction zero_p{};
        for (int k = 0; k < 4; ++k) {
            CHECK(!va_cal.feed_sample(zero_p, 1000 + k * 40));
        }
        CHECK(va_cal.feed_sample(zero_p, 1250));

        EmotionPrediction fb_mixed{};
        fb_mixed.logits = {kNaN, 1.0f, kInf, -kInf, 0.0f, 0.0f, 0.0f, 0.0f};
        fb_mixed.probs = {kNaN, 0.10f, -0.50f, 1.50f, 0.70f, 0.20f, kInf, 0.0f};
        fb_mixed.top_index = 99;
        fb_mixed.top_confidence = kNaN;
        fb_mixed.has_va = true;
        fb_mixed.valence = kNaN;
        fb_mixed.arousal = -kInf;
        const auto safe_mixed = va_cal.apply(fb_mixed);
        CHECK(safe_mixed.probs[0] == 0.0f && safe_mixed.probs[2] == 0.0f &&
              safe_mixed.probs[3] == 1.0f && safe_mixed.probs[6] == 0.0f);
        CHECK(safe_mixed.top_index == 3);
        CHECK(safe_mixed.top_confidence == 1.0f);
        CHECK(safe_mixed.valence == 0.0f && safe_mixed.arousal == 0.0f);
        for (int i = 0; i < kNumEmotions; ++i) {
            CHECK(std::isfinite(safe_mixed.logits[i]));
            CHECK(std::isfinite(safe_mixed.probs[i]));
        }

        EmotionPrediction fb_zero{};
        fb_zero.logits[2] = kInf;
        fb_zero.probs = {kNaN, -1.0f, 0.0f, kInf, -kInf, 0.0f, -0.1f, 0.0f};
        fb_zero.top_index = 0;
        fb_zero.top_confidence = 0.95f;
        const auto safe_zero = va_cal.apply(fb_zero);
        CHECK(safe_zero.top_index == 5);
        CHECK(safe_zero.top_confidence == 0.0f);

        EmotionPrediction fb_tie{};
        fb_tie.logits[0] = kNaN;
        fb_tie.probs = {0.0f, 0.55f, 0.0f, 0.55f, 0.55f, 0.0f, 0.0f, 0.0f};
        fb_tie.top_index = 4;
        fb_tie.top_confidence = 0.1f;
        const auto safe_tie = va_cal.apply(fb_tie);
        CHECK(safe_tie.top_index == 1);
        CHECK(std::abs(safe_tie.top_confidence - 0.55f) < 1e-6f);

        EmotionPrediction cal_va_bad{};
        cal_va_bad.logits.fill(0.0f);
        cal_va_bad.has_va = true;
        cal_va_bad.valence = kNaN;
        cal_va_bad.arousal = kInf;
        const auto out_va_bad = va_cal.apply(cal_va_bad);
        CHECK(out_va_bad.valence == 0.0f && !std::signbit(out_va_bad.valence));
        CHECK(out_va_bad.arousal == 0.0f && !std::signbit(out_va_bad.arousal));

        EmotionPrediction cal_va_neg0{};
        cal_va_neg0.logits.fill(0.0f);
        cal_va_neg0.has_va = true;
        cal_va_neg0.valence = -kInf;
        cal_va_neg0.arousal = -0.0f;
        const auto out_va_neg0 = va_cal.apply(cal_va_neg0);
        CHECK(out_va_neg0.valence == 0.0f && !std::signbit(out_va_neg0.valence));
        CHECK(out_va_neg0.arousal == 0.0f && !std::signbit(out_va_neg0.arousal));

        EmotionPrediction cal_va_good{};
        cal_va_good.logits.fill(0.0f);
        cal_va_good.has_va = true;
        cal_va_good.valence = 0.62f;
        cal_va_good.arousal = -0.35f;
        const auto out_va_good = va_cal.apply(cal_va_good);
        CHECK(std::abs(out_va_good.valence - 0.62f) < 1e-6f);
        CHECK(std::abs(out_va_good.arousal - (-0.35f)) < 1e-6f);
    }

    // (c) Equal-prob tie-breaking (lowest enabled index wins)
    {
        TriggerConfig tie_cfg;
        tie_cfg.threshold = 0.70f;
        tie_cfg.hysteresis = 0.0f;
        tie_cfg.smooth_alpha = 0.0f;
        tie_cfg.hold_ms = 0;
        EmotionTrigger tie_trig(tie_cfg);

        EmotionPrediction tie_0_4{};
        tie_0_4.probs[0] = 0.80f; // Anger
        tie_0_4.probs[4] = 0.80f; // Happiness
        const auto st_04 = tie_trig.update(tie_0_4, box, 1000);
        CHECK(st_04.visible && st_04.emotion_index == 0 && st_04.emotion == "Anger");

        EmotionPrediction tie_4_7{};
        tie_4_7.probs[4] = 0.80f; // Happiness
        tie_4_7.probs[7] = 0.80f; // Surprise
        const auto st_47 = tie_trig.update(tie_4_7, box, 1050);
        CHECK(st_47.visible && st_47.emotion_index == 4 && st_47.emotion == "Happiness");

        NeutralCalibrator tie_cal(200, 0.0f);
        tie_cal.start(1000);
        EmotionPrediction uniform{};
        for (int k = 0; k < 4; ++k) {
            CHECK(!tie_cal.feed_sample(uniform, 1000 + k * 40));
        }
        CHECK(tie_cal.feed_sample(uniform, 1250));
        const auto tie_cal_out = tie_cal.apply(uniform);
        CHECK(tie_cal_out.top_index == 0);
    }

    // (d) 0.01f release_thres floor (threshold=0.01, hysteresis=0.009 -> raw diff 0.001 floored to 0.01)
    {
        TriggerConfig floor_cfg;
        floor_cfg.threshold = 0.01f;
        floor_cfg.hysteresis = 0.009f;
        floor_cfg.smooth_alpha = 0.0f;
        floor_cfg.hold_ms = 0;
        EmotionTrigger floor_trig(floor_cfg);

        EmotionPrediction p_trig{};
        p_trig.probs[4] = 0.02f;
        CHECK(floor_trig.update(p_trig, box, 1000).visible);

        EmotionPrediction p_at_floor{};
        p_at_floor.probs[4] = 0.01f;
        CHECK(floor_trig.update(p_at_floor, box, 1033).visible);

        EmotionPrediction p_below_floor{};
        p_below_floor.probs[4] = 0.005f;
        CHECK(!floor_trig.update(p_below_floor, box, 1066).visible);
    }

    // (e) Cross-emotion hysteresis isolation
    {
        TriggerConfig iso_cfg;
        iso_cfg.threshold = 0.70f;
        iso_cfg.hysteresis = 0.10f; // release_thres = 0.60
        iso_cfg.smooth_alpha = 0.0f;
        iso_cfg.hold_ms = 0;
        EmotionTrigger iso_trig(iso_cfg);

        auto st_h = iso_trig.update(happy, box, 1000);
        CHECK(st_h.visible && st_h.emotion_index == 4 && st_h.emotion == "Happiness");

        EmotionPrediction cross{};
        cross.probs[4] = 0.10f;
        cross.probs[7] = 0.65f;
        auto st_cross = iso_trig.update(cross, box, 1033);
        CHECK(!st_cross.visible);
        CHECK(st_cross.emotion_index == 7 && st_cross.emotion == "Surprise");
        CHECK(std::abs(st_cross.confidence - 0.65f) < 1e-5f);
    }
}

void test_calibrator_pre_start_timestamp_rejection() {
    // 18. NeutralCalibrator pre-start timestamp rejection
    NeutralCalibrator pre_cal(400, 2.5f);
    pre_cal.start(5000);

    EmotionPrediction poison{};
    poison.logits = {500.0f, -500.0f, 250.0f, -250.0f, 100.0f, -100.0f, 50.0f, -50.0f};
    CHECK(!pre_cal.feed_sample(poison, 0));
    CHECK(!pre_cal.feed_sample(poison, 4900));
    CHECK(!pre_cal.feed_sample(poison, 4999));
    CHECK(pre_cal.is_calibrating() && !pre_cal.is_calibrated());
    CHECK(pre_cal.sample_count() == 0);

    EmotionPrediction clean{};
    clean.logits = {2.0f, 1.0f, -0.5f, 0.0f, 0.25f, 1.5f, -1.0f, 0.5f};
    CHECK(!pre_cal.feed_sample(clean, 5000));
    CHECK(pre_cal.sample_count() == 1);
    CHECK(!pre_cal.feed_sample(clean, 5100));
    CHECK(!pre_cal.feed_sample(clean, 5200));
    CHECK(!pre_cal.feed_sample(clean, 5300));
    CHECK(pre_cal.sample_count() == 4);
    CHECK(pre_cal.feed_sample(clean, 5400));
    CHECK(!pre_cal.is_calibrating() && pre_cal.is_calibrated());
    CHECK(pre_cal.sample_count() == 5);
    for (int i = 0; i < kNumEmotions; ++i) {
        CHECK(std::abs(pre_cal.baseline()[i] - clean.logits[i]) < 1e-5f);
    }
}

void test_active_emotion_hysteresis_stickiness() {
    // 19. Active-emotion hysteresis stickiness against a higher competing sub-threshold emotion
    const EmotionPrediction happy = make_happy_pred();
    const NormalizedBox box = make_default_box();

    // (a) Pure hysteresis stickiness (hold_ms == 0)
    {
        TriggerConfig sticky_cfg;
        sticky_cfg.threshold = 0.70f;
        sticky_cfg.hysteresis = 0.10f; // release_thres = 0.60
        sticky_cfg.smooth_alpha = 0.0f;
        sticky_cfg.hold_ms = 0;
        EmotionTrigger t(sticky_cfg);

        auto s0 = t.update(happy, box, 1000);
        CHECK(s0.visible && s0.emotion_index == 4 && s0.emotion == "Happiness");

        EmotionPrediction comp{};
        comp.probs[4] = 0.62f;
        comp.probs[7] = 0.68f;
        auto s1 = t.update(comp, box, 1033);
        CHECK(s1.visible);
        CHECK(s1.emotion_index == 4 && s1.emotion == "Happiness" && s1.emoji == "😄");
        CHECK(std::abs(s1.confidence - 0.62f) < 1e-5f);

        EmotionPrediction comp_edge{};
        comp_edge.probs[4] = 0.60f;
        comp_edge.probs[7] = 0.699f;
        auto s2 = t.update(comp_edge, box, 1066);
        CHECK(s2.visible && s2.emotion_index == 4 && s2.emotion == "Happiness");
        CHECK(std::abs(s2.confidence - 0.60f) < 1e-5f);

        EmotionPrediction comp_rel{};
        comp_rel.probs[4] = 0.599f;
        comp_rel.probs[7] = 0.699f;
        auto s3 = t.update(comp_rel, box, 1100);
        CHECK(!s3.visible);
        CHECK(s3.emotion_index == 7 && s3.emotion == "Surprise" && s3.emoji == "😲");
        CHECK(std::abs(s3.confidence - 0.699f) < 1e-5f);

        CHECK(t.update(happy, box, 1200).visible);
        CHECK(t.update(comp, box, 1233).emotion_index == 4);
        EmotionPrediction comp_win{};
        comp_win.probs[4] = 0.62f;
        comp_win.probs[7] = 0.70f;
        auto s4 = t.update(comp_win, box, 1266);
        CHECK(s4.visible && s4.emotion_index == 7 && s4.emotion == "Surprise");
        CHECK(std::abs(s4.confidence - 0.70f) < 1e-5f);
    }

    // (b) With hold_ms > 0, sticky hysteresis against a higher sub-threshold competitor also extends hold_until
    {
        TriggerConfig hold_cfg;
        hold_cfg.threshold = 0.70f;
        hold_cfg.hysteresis = 0.10f;
        hold_cfg.smooth_alpha = 0.0f;
        hold_cfg.hold_ms = 500;
        EmotionTrigger t(hold_cfg);

        auto h0 = t.update(happy, box, 1000);
        CHECK(h0.visible && h0.emotion_index == 4);

        EmotionPrediction comp{};
        comp.probs[4] = 0.61f;
        comp.probs[7] = 0.69f;
        auto h1 = t.update(comp, box, 1400);
        CHECK(h1.visible && h1.emotion_index == 4 && std::abs(h1.confidence - 0.61f) < 1e-5f);

        EmotionPrediction low_both{};
        low_both.probs[4] = 0.10f;
        low_both.probs[7] = 0.20f;
        auto h2 = t.update(low_both, box, 1600);
        CHECK(h2.visible && h2.emotion_index == 4 && std::abs(h2.confidence - 0.10f) < 1e-5f);

        auto h3 = t.update(low_both, box, 1650);
        CHECK(!h3.visible && h3.emotion_index == 7 && std::abs(h3.confidence - 0.20f) < 1e-5f);
    }
}

void test_monotonic_timestamp_watermark_and_hidden_rejection() {
    // 20. Monotonic timestamp watermark in EmotionTrigger::update(), update_no_face(), and clear_active()
    const EmotionPrediction happy = make_happy_pred();
    const EmotionPrediction neutral = make_neutral_pred();
    const NormalizedBox box = make_default_box();

    // (a) Out-of-order update() & update_no_face() from visible state leave state, seq, timestamp, EMA, hold, and boxes untouched
    {
        TriggerConfig mcfg;
        mcfg.threshold = 0.70f;
        mcfg.hysteresis = 0.10f;
        mcfg.smooth_alpha = 0.50f;
        mcfg.hold_ms = 1000;
        EmotionTrigger mt(mcfg);

        const NormalizedBox box_a{true, 0.30f, 0.40f, 0.20f, 0.30f};
        const NormalizedBox box_b{true, 0.75f, 0.65f, 0.18f, 0.22f};

        EmotionPrediction p_happy{};
        p_happy.probs[4] = 0.80f;
        p_happy.has_va = true;
        p_happy.valence = 0.60f;
        p_happy.arousal = 0.40f;

        EmotionPrediction p_surprise{};
        p_surprise.probs[7] = 0.96f;
        p_surprise.has_va = true;
        p_surprise.valence = -0.50f;
        p_surprise.arousal = 0.95f;

        const auto st0 = mt.update(p_happy, box_a, 5000);
        CHECK(st0.visible && st0.emotion == "Happiness" && st0.timestamp_ms == 5000 && st0.seq == 1);

        check_state_identical(mt.update(p_surprise, box_b, 4999), st0);
        check_state_identical(mt.update(neutral, box_b, 1000), st0);
        check_state_identical(mt.update(p_surprise, box_b, 0), st0);
        check_state_identical(mt.update(p_surprise, box_b, -5000), st0);
        check_state_identical(mt.update(p_surprise, box_b, std::numeric_limits<int64_t>::min()), st0);

        check_state_identical(mt.update_no_face(4999), st0);
        check_state_identical(mt.update_no_face(1000), st0);
        check_state_identical(mt.update_no_face(std::numeric_limits<int64_t>::min()), st0);
        check_state_identical(mt.state(), st0);

        // Prove EMA history was neither blended by backwards update() nor cleared by backwards update_no_face():
        //   expected ema_probs_[4] = 0.5*0.80 + 0.5*0.20 = 0.50
        //   expected ema_valence_  = 0.5*0.60 + 0.5*0.20 = 0.40
        //   expected ema_arousal_  = 0.5*0.40 + 0.5*0.00 = 0.20
        EmotionPrediction p_probe{};
        p_probe.probs[4] = 0.20f;
        p_probe.has_va = true;
        p_probe.valence = 0.20f;
        p_probe.arousal = 0.00f;
        const auto st1 = mt.update(p_probe, box_b, 5033);
        CHECK(st1.visible && st1.emotion == "Happiness");
        CHECK(st1.timestamp_ms == 5033 && st1.seq == st0.seq + 1);
        CHECK(std::abs(st1.confidence - 0.50f) < 1e-5f);
        CHECK(std::abs(st1.valence - 0.40f) < 1e-5f);
        CHECK(std::abs(st1.arousal - 0.20f) < 1e-5f);
        CHECK(st1.face_box.valid && st1.face_box.x == box_b.x);

        CHECK(mt.update(neutral, box_b, 5999).visible);
        CHECK(!mt.update(neutral, box_b, 6000).visible);
    }

    // (b) Hidden-state rejection: backwards update() & update_no_face() from hidden state
    //     (with live EMA) must NOT trigger a stale emotion, mutate face_box, or corrupt EMA
    {
        TriggerConfig hcfg;
        hcfg.threshold = 0.70f;
        hcfg.smooth_alpha = 0.50f;
        hcfg.hold_ms = 500;
        EmotionTrigger ht(hcfg);

        const NormalizedBox box_a{true, 0.25f, 0.35f, 0.20f, 0.25f};
        const NormalizedBox box_b{true, 0.70f, 0.60f, 0.22f, 0.28f};

        EmotionPrediction mild_sad{};
        mild_sad.probs[6] = 0.40f; // Sadness below threshold
        mild_sad.has_va = true;
        mild_sad.valence = -0.40f;
        mild_sad.arousal = 0.20f;

        const auto h0 = ht.update(mild_sad, box_a, 5000);
        CHECK(!h0.visible && h0.emotion_index == 6 && h0.emotion == "Sadness");
        CHECK(h0.timestamp_ms == 5000 && h0.seq == 1 && h0.face_box.valid && h0.face_box.x == box_a.x);

        // Stale high-confidence happy & surprise predictions from earlier timestamps MUST NOT trigger!
        EmotionPrediction stale_happy{};
        stale_happy.probs[4] = 0.99f;
        stale_happy.has_va = true;
        stale_happy.valence = 0.90f;
        stale_happy.arousal = 0.90f;
        check_state_identical(ht.update(stale_happy, box_b, 4999), h0);
        check_state_identical(ht.update(stale_happy, box_b, 1000), h0);
        check_state_identical(ht.update_no_face(4999), h0);
        check_state_identical(ht.state(), h0);

        // Next forward frame proves EMA was untouched by rejected stale_happy & update_no_face:
        //   ema_probs_[6] = 0.5*0.40 + 0.5*0.20 = 0.30, ema_probs_[4] = 0.5*0.0 + 0.5*0.20 = 0.10
        EmotionPrediction next_mild{};
        next_mild.probs[6] = 0.20f;
        next_mild.probs[4] = 0.20f;
        next_mild.has_va = true;
        next_mild.valence = 0.00f;
        next_mild.arousal = 0.00f;
        const auto h1 = ht.update(next_mild, box_b, 5033);
        CHECK(!h1.visible && h1.emotion_index == 6 && h1.emotion == "Sadness");
        CHECK(h1.timestamp_ms == 5033 && h1.seq == 2);
        CHECK(std::abs(h1.confidence - 0.30f) < 1e-5f);
        CHECK(std::abs(h1.valence - (-0.20f)) < 1e-5f);
        CHECK(std::abs(h1.arousal - 0.10f) < 1e-5f);
        CHECK(h1.face_box.valid && h1.face_box.x == box_b.x);
    }

    // (c) Backwards update() after update_no_face() does not re-initialize EMA or re-trigger; equal timestamp works
    {
        TriggerConfig mcfg;
        mcfg.threshold = 0.70f;
        mcfg.smooth_alpha = 0.50f;
        mcfg.hold_ms = 500;
        EmotionTrigger mt(mcfg);

        CHECK(mt.update(happy, box, 1000).visible);
        const auto nf = mt.update_no_face(2000);
        CHECK(!nf.visible && nf.timestamp_ms == 2000 && !nf.face_box.valid);

        check_state_identical(mt.update(happy, box, 1999), nf);

        EmotionPrediction p_low{};
        p_low.probs[4] = 0.30f;
        const auto eq = mt.update(p_low, box, 2000);
        CHECK(!eq.visible && eq.timestamp_ms == 2000 && eq.seq == nf.seq + 1);
        CHECK(std::abs(eq.confidence - 0.30f) < 1e-5f);
    }

    // (d) Negative initial timestamps (explicit has_last_ms_ flag, not 0 sentinel)
    {
        TriggerConfig mcfg;
        mcfg.threshold = 0.70f;
        mcfg.smooth_alpha = 0.0f;
        mcfg.hold_ms = 500;

        EmotionTrigger nt1(mcfg);
        const auto n0 = nt1.update(happy, box, -10000);
        CHECK(n0.visible && n0.timestamp_ms == -10000 && n0.seq == 1);
        EmotionPrediction p_surp{};
        p_surp.probs[7] = 0.95f;
        check_state_identical(nt1.update(p_surp, box, -10001), n0);
        check_state_identical(nt1.update_no_face(-10001), n0);
        const auto n_eq = nt1.update(p_surp, box, -10000);
        CHECK(n_eq.visible && n_eq.emotion == "Surprise" && n_eq.timestamp_ms == -10000 && n_eq.seq == 2);

        EmotionTrigger nt2(mcfg);
        const auto nf0 = nt2.update_no_face(-5000);
        CHECK(!nf0.visible && nf0.timestamp_ms == -5000 && nf0.seq == 1);
        check_state_identical(nt2.update(happy, box, -5001), nf0);
        const auto nf1 = nt2.update(happy, box, -5000);
        CHECK(nf1.visible && nf1.timestamp_ms == -5000 && nf1.seq == 2);

        EmotionTrigger nt3(mcfg);
        const auto z0 = nt3.update(happy, box, 0);
        CHECK(z0.visible && z0.timestamp_ms == 0 && z0.seq == 1);
        check_state_identical(nt3.update(p_surp, box, -1), z0);
        check_state_identical(nt3.update_no_face(-1), z0);
    }

    // (e) clear_active() preserves has_last_ms_ and last_ms_ watermark across resets
    {
        TriggerConfig mcfg;
        mcfg.threshold = 0.70f;
        mcfg.smooth_alpha = 0.50f;
        mcfg.hold_ms = 1000;
        EmotionTrigger ct(mcfg);

        // clear_active() before any update keeps has_last_ms_ == false so negative initial ts remains valid
        ct.clear_active();
        const auto init_neg = ct.update(happy, box, -200);
        CHECK(init_neg.visible && init_neg.timestamp_ms == -200 && init_neg.seq == 1);

        const auto active = ct.update(happy, box, 5000);
        CHECK(active.visible && active.timestamp_ms == 5000 && active.seq == 2);
        ct.clear_active();
        const EmotionState cleared = ct.state();
        CHECK(!cleared.visible && cleared.emotion_index == 5 && cleared.emotion == "Neutral");
        CHECK(cleared.timestamp_ms == 5000 && cleared.seq == 2);
        CHECK(!cleared.face_box.valid && !cleared.framed_box.valid);

        check_state_identical(ct.update(happy, box, 4999), cleared);
        check_state_identical(ct.update(happy, box, 1000), cleared);
        check_state_identical(ct.update_no_face(4999), cleared);
        check_state_identical(ct.update_no_face(-1000), cleared);

        EmotionPrediction p_fresh{};
        p_fresh.probs[4] = 0.25f;
        const auto resumed = ct.update(p_fresh, box, 5000);
        CHECK(!resumed.visible && resumed.timestamp_ms == 5000 && resumed.seq == 3);
        CHECK(std::abs(resumed.confidence - 0.25f) < 1e-5f);
    }
}

// An EmotionSession that shows Happiness since `now_ms`, held for 1500 ms.
EmotionSession happy_session(const FramingState& framing, int64_t now_ms) {
    TriggerConfig cfg;
    cfg.smooth_alpha = 0.0f;
    cfg.hold_ms = 1500;
    EmotionSession session(cfg, 500, 2.5f);
    CHECK(!session.update(make_happy_pred(), false, &framing, now_ms));
    CHECK(session.state().visible && session.state().emotion == "Happiness" && !session.state().calibrating);
    return session;
}

FramingState make_framing(float face_x) {
    FramingState framing;
    framing.face = {true, face_x, 0.5f, 0.2f, 0.3f};
    framing.face_rel = {true, face_x + 0.1f, 0.5f, 0.3f, 0.4f};
    return framing;
}

void test_session_capture_loss() {
    const FramingState framing = make_framing(0.5f);
    EmotionSession session = happy_session(framing, 1000);

    // Still held: the emotion stays, but nobody is in view any more
    CHECK(session.settle_capture_loss(1500));
    CHECK(session.state().visible && !session.state().face_box.valid && !session.state().framed_box.valid);
    CHECK(!session.settle_capture_loss(2000)); // nothing new to tell
    // The hold ends during the outage
    CHECK(session.settle_capture_loss(2600));
    CHECK(!session.state().visible && session.state().emotion_index == kNeutralEmotionIndex);
    CHECK(!session.settle_capture_loss(4600));

    // A calibration goes on afterwards, and no emotion shows until then
    session.start_calibration(4700);
    CHECK(!session.update(std::nullopt, false, &framing, 4800));
    CHECK(session.state().face_box.valid);
    CHECK(session.settle_capture_loss(5000));
    CHECK(session.state().calibrating && !session.state().visible && !session.state().face_box.valid);
    CHECK(session.calibrator().is_calibrating());
}

void test_session_calibration() {
    const FramingState framing = make_framing(0.5f);
    EmotionSession session = happy_session(framing, 1000);

    session.start_calibration(1100);
    CHECK(session.state().calibrating && !session.state().visible); // at once, although the hold lasts until 2500
    EmotionPrediction resting = make_resting_angry_pred();
    resting.probs[0] = 0.75f; // over the threshold until the calibration knows this face
    for (int64_t now = 1200; now < 1700; now += 100) {
        CHECK(!session.update(resting, false, &framing, now));
        CHECK(session.state().calibrating && !session.state().visible && session.state().face_box.valid);
    }
    CHECK(!session.update(std::nullopt, false, nullptr, 1650)); // the face is away for a moment
    CHECK(session.state().calibrating);
    CHECK(session.update(resting, false, &framing, 1700));
    CHECK(!session.state().calibrating && !session.state().visible);
    CHECK(!session.update(resting, false, &framing, 1800));
    CHECK(session.calibrator().is_calibrated() && !session.state().visible);

    session.reset_calibration(1900);
    CHECK(!session.calibrator().is_calibrated() && !session.state().calibrating);
    CHECK(!session.update(resting, false, &framing, 2000));
    CHECK(session.state().visible && session.state().emotion == "Anger");
    session.reset_calibration(2100);
    CHECK(!session.state().visible);

    session.start_calibration(2200);
    session.reset_calibration(2300); // cancels it
    CHECK(!session.state().calibrating && !session.calibrator().is_calibrating());
}

void test_session_failed_inference_and_face_position() {
    EmotionSession session = happy_session(make_framing(0.5f), 1000);

    // Between predictions the emotion stays, however long it takes, and the boxes follow the face
    const FramingState moved = make_framing(0.7f);
    CHECK(!session.update(std::nullopt, false, &moved, 2600));
    CHECK(session.state().visible);
    CHECK(session.state().face_box.x == moved.face.x && session.state().framed_box.x == moved.face_rel.x);

    // A model that fails lets it fade, although the face is still there
    CHECK(!session.update(make_happy_pred(), false, &moved, 3000));
    CHECK(!session.update(std::nullopt, true, &moved, 4400));
    CHECK(session.state().visible && session.state().face_box.valid);
    CHECK(!session.update(std::nullopt, true, &moved, 4500));
    CHECK(!session.state().visible && session.state().face_box.valid);
}

void test_session_stop() {
    const FramingState framing = make_framing(0.5f);
    EmotionSession session = happy_session(framing, 1000);
    const uint64_t seq = session.state().seq;
    CHECK(session.stop(1100)); // although the hold lasts until 2500
    CHECK(!session.state().visible && session.state().emotion_index == kNeutralEmotionIndex && session.state().seq > seq);
    CHECK(!session.stop(1200));

    session.start_calibration(1300);
    CHECK(session.stop(1400));
    CHECK(!session.state().calibrating && !session.state().visible);
}

} // namespace

int main() {
    test_threshold_hysteresis_hold_and_json();
    test_neutral_calibrator_basics();
    test_update_no_face_clears_confidence();
    test_non_finite_guards_and_json_sanitization();
    test_compute_emotion_roi_bounds();
    test_ema_smoothing_and_no_face_reset();
    test_active_emotion_switching_and_hold_extension();
    test_parse_emotion_list_edge_cases();
    test_calibrator_reset_min_samples_and_extreme_logits();
    test_hidden_state_sync_clamps_saturation_and_escaping();
    test_calibrator_live_recalibration_and_int64_spans();
    test_no_face_va_clearing_clear_active_and_getters();
    test_config_clamps_include_neutral_zero_bounds_and_roi_extremes();
    test_monotonic_hold_and_overflow_safe_roi();
    test_calibrator_overflow_va_sanitization_ties_and_isolation();
    test_calibrator_pre_start_timestamp_rejection();
    test_active_emotion_hysteresis_stickiness();
    test_monotonic_timestamp_watermark_and_hidden_rejection();
    test_session_capture_loss();
    test_session_calibration();
    test_session_failed_inference_and_face_position();
    test_session_stop();

    std::cout << "All trigger & calibration tests passed!\n";
    return 0;
}
