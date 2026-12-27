#include "single_image.hpp"

#include "features/auto_framer.hpp"
#include "features/emotion_trigger.hpp"
#include "features/gesture_reactions.hpp"

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>

namespace ofe {
namespace {

struct SingleImageFaceReport {
    const FaceBox& face;
    const FramingResult& framing;
    const EmotionPrediction* emotion = nullptr;
    double det_ms = 0.0;
    double emo_ms = 0.0;
};

void print_single_image_face_report(const AppConfig& cfg,
                                    const SingleImageFaceReport& report) {
    const auto& f = report.face;
    std::cout << std::fixed << std::setprecision(2)
              << "Face @ (" << static_cast<int>(f.x1) << " " << static_cast<int>(f.y1)
              << " " << static_cast<int>(f.x2) << " " << static_cast<int>(f.y2)
              << ") score=" << std::setprecision(4) << f.score;
    if (report.emotion != nullptr) {
        const int emo_idx = sanitize_emotion_index(report.emotion->top_index);
        std::cout << " | " << kEmotionNames[emo_idx] << " "
                  << kEmotionEmojis[emo_idx] << " (" << std::setprecision(1)
                  << (report.emotion->top_confidence * 100.0f) << "%)";
        if (report.emotion->has_va) {
            std::cout << std::setprecision(2)
                      << " V=" << report.emotion->valence << " A=" << report.emotion->arousal;
        }
    }

    if (cfg.enable_camera) {
        std::cout << std::setprecision(2)
                  << " | crop=(" << static_cast<int>(report.framing.crop_px.x) << ","
                  << static_cast<int>(report.framing.crop_px.y) << " "
                  << static_cast<int>(report.framing.crop_px.w) << "x"
                  << static_cast<int>(report.framing.crop_px.h) << " "
                  << report.framing.state.zoom << "x)";
    }

    std::cout << std::setprecision(2) << " | det=" << report.det_ms << "ms";
    if (report.emotion != nullptr) {
        std::cout << " emo=" << report.emo_ms << "ms total=" << (report.det_ms + report.emo_ms) << "ms";
    }
    std::cout << "\n";
}

bool run_single_image_face_and_emotion(const AppConfig& cfg,
                                       const FrameRGB& frame,
                                       const LoadedModels& models) {
    if (!models.detector) {
        return true;
    }
    if (stop_requested()) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto faces = models.detector->detect_rgb(
        frame.data.data(), frame.width, frame.height, cfg.face_conf);
    const auto t1 = std::chrono::steady_clock::now();
    if (stop_requested()) {
        return false;
    }

    AutoFrameConfig effective_framing = cfg.framing;
    effective_framing.enabled = cfg.enable_camera && cfg.framing.enabled;
    AutoFramer framer(effective_framing);
    const auto framing = framer.update(faces, frame.width, frame.height, 0);

    if (framing.tracked_face_index < 0 ||
        static_cast<size_t>(framing.tracked_face_index) >= faces.size()) {
        std::cout << "No face detected in " << cfg.image_path << "\n";
        return true;
    }

    const auto& face = faces[static_cast<size_t>(framing.tracked_face_index)];
    const double det_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double emo_ms = 0.0;
    EmotionPrediction pred{};
    if (models.classifier) {
        if (stop_requested()) {
            return false;
        }
        const PixelRoi roi = compute_emotion_roi(
            face, is_scrfd_detector(*models.detector), frame.width, frame.height);
        const auto t_emo0 = std::chrono::steady_clock::now();
        pred = models.classifier->predict_roi_rgb(
            frame.data.data(), frame.width, frame.height, roi.x1, roi.y1, roi.x2, roi.y2);
        const auto t_emo1 = std::chrono::steady_clock::now();
        emo_ms = std::chrono::duration<double, std::milli>(t_emo1 - t_emo0).count();
        if (stop_requested()) {
            return false;
        }
    }

    print_single_image_face_report(
        cfg,
        SingleImageFaceReport{face, framing, models.classifier ? &pred : nullptr, det_ms, emo_ms});
    return true;
}

void run_single_image_hands(const AppConfig& cfg,
                            const FrameRGB& frame,
                            const LoadedModels& models) {
    if (!models.hand_detector || stop_requested()) {
        return;
    }

    const auto th0 = std::chrono::steady_clock::now();
    const auto hands = models.hand_detector->detect_rgb(
        frame.data.data(), frame.width, frame.height, cfg.hand_conf, 2);
    const auto th1 = std::chrono::steady_clock::now();
    if (stop_requested()) {
        return;
    }

    const double hand_ms = std::chrono::duration<double, std::milli>(th1 - th0).count();
    std::cout << std::fixed << std::setprecision(2)
              << "Hands detected: " << hands.size()
              << " | candidate=" << reaction_id_str(detect_reaction_candidate(hands))
              << " | hand=" << hand_ms << "ms\n";
    for (size_t i = 0; i < hands.size(); ++i) {
        const auto& h = hands[i];
        std::cout << "  hand[" << i << "] palm=" << h.palm_score
                  << " score=" << h.landmark_score
                  << " pose=" << hand_pose_name(classify_hand_pose(h))
                  << " wrist=(" << h.points[0].x << "," << h.points[0].y << ")"
                  << " thumb=(" << h.points[4].x << "," << h.points[4].y << ")"
                  << " idx=(" << h.points[8].x << "," << h.points[8].y << ")"
                  << " mid=(" << h.points[12].x << "," << h.points[12].y << ")"
                  << " pnk=(" << h.points[20].x << "," << h.points[20].y << ")\n";
    }
}

} // namespace

int run_single_image(const AppConfig& cfg,
                     const FrameRGB& frame,
                     const LoadedModels& models) {
    if (!run_single_image_face_and_emotion(cfg, frame, models) || stop_requested()) {
        return 0;
    }
    run_single_image_hands(cfg, frame, models);
    return 0;
}

} // namespace ofe
