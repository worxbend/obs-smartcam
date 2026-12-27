#pragma once

#include <array>

namespace ofe {

struct FaceLandmark {
    float x = 0.0f;
    float y = 0.0f;
};

struct FaceBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    bool has_landmarks = false;
    // Standard 5-point landmarks: 0=left_eye, 1=right_eye, 2=nose, 3=left_mouth, 4=right_mouth
    std::array<FaceLandmark, 5> landmarks{};
};

struct PixelRoi {
    int x1 = 0;
    int y1 = 0;
    int x2 = 0;
    int y2 = 0;
};

enum class FaceModelKind {
    Scrfd10gKps,    // Best accuracy & landmark stability (640px dynamic, 8.1 MB)
    Scrfd2_5gKps,   // Fast high-accuracy (640px dynamic, 1.6 MB)
    RetinaFace320,  // Ultra-lightweight legacy fallback (320px, 834 KB)
};

// File name of the model without its extensions; also in cmake/embed_models.cmake.
constexpr const char* face_model_name(FaceModelKind kind) {
    switch (kind) {
        case FaceModelKind::Scrfd10gKps: return "scrfd_10g_kps";
        case FaceModelKind::Scrfd2_5gKps: return "scrfd_2.5g_kps";
        case FaceModelKind::RetinaFace320: return "RetinaFace_mobile320";
    }
    return "";
}

// Long edge of the SCRFD input, in pixels; RetinaFace320 has a fixed size.
inline constexpr int kMinFaceInputSize = 256;
inline constexpr int kMaxFaceInputSize = 960;

constexpr int kNumEmotions = 8;
inline constexpr int kNeutralEmotionIndex = 5; // in the two lists below

inline constexpr std::array<const char*, kNumEmotions> kEmotionNames = {
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
};

inline constexpr std::array<const char*, kNumEmotions> kEmotionEmojis = {
    "😠",
    "😒",
    "🤢",
    "😨",
    "😄",
    "😐",
    "😢",
    "😲",
};

struct EmotionPrediction {
    std::array<float, kNumEmotions> logits{};
    std::array<float, kNumEmotions> probs{};
    int top_index = kNeutralEmotionIndex;
    float top_confidence = 0.0f;
    bool has_va = false;
    float valence = 0.0f;
    float arousal = 0.0f;
};

enum class EmotionModelKind {
    MbfVaMtl,         // 112x112, mean=0.5, std=0.5, 8 emotions + Valence/Arousal
    EnetB0BestVgaf,   // 224x224, ImageNet mean/std, 8 emotions
};

// As face_model_name().
constexpr const char* emotion_model_name(EmotionModelKind kind) {
    switch (kind) {
        case EmotionModelKind::MbfVaMtl: return "mbf_va_mtl";
        case EmotionModelKind::EnetB0BestVgaf: return "enet_b0_8_best_vgaf";
    }
    return "";
}

struct HandPoint {
    float x = 0.0f; // pixel X in source image
    float y = 0.0f; // pixel Y in source image
    float z = 0.0f; // relative depth from MediaPipe landmark model
};

struct HandLandmarks {
    float palm_score = 0.0f;
    float landmark_score = 0.0f;
    float cx = 0.0f; // center X in source pixels
    float cy = 0.0f; // center Y in source pixels
    float size = 0.0f;
    // Standard MediaPipe 21 hand landmarks:
    // 0: wrist
    // 1-4: thumb (CMC, MCP, IP, TIP)
    // 5-8: index (MCP, PIP, DIP, TIP)
    // 9-12: middle (MCP, PIP, DIP, TIP)
    // 13-16: ring (MCP, PIP, DIP, TIP)
    // 17-20: pinky (MCP, PIP, DIP, TIP)
    std::array<HandPoint, 21> points{};
};

} // namespace ofe
