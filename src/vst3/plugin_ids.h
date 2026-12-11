#pragma once

#include "pluginterfaces/base/funknown.h"
#include "pluginterfaces/vst/vsttypes.h"

#include <cmath>

namespace fast_dpdfnet::vst3 {

// Unique 128-bit VST3 component IDs (Processor & Controller)
static const Steinberg::FUID kProcessorUID(0x6D4F8E2A, 0x91C34B57, 0xA82E1F04, 0x3C9D7B11);
static const Steinberg::FUID kControllerUID(0x6D4F8E2A, 0x91C34B57, 0xA82E1F04, 0x3C9D7B22);

enum ParamID : Steinberg::Vst::ParamID {
    kParamBypass = 100,
    kParamMix = 101,
    kParamInputGain = 102,
    kParamOutputGain = 103,
    kParamChunkMode = 104,
    kParamModel = 105,
    kParamMaxReduction = 106,
    kParamSmoothness = 107,   // 0..100% asymmetric temporal gain smoothing (default 35%)
    kParamAirPreserve = 108,
    kParamDereverb = 109
};

constexpr int kNumChunkModes = 4;
constexpr int kChunkModeFrames[kNumChunkModes] = { 1, 2, 4, 10 };
constexpr const char* kChunkModeLabels[kNumChunkModes] = {
    "10 ms (Low Latency)",
    "20 ms",
    "40 ms (Balanced)",
    "100 ms (Ultra Low CPU)"
};

constexpr float kGainMinDb = -24.0f;
constexpr float kGainMaxDb = 24.0f;

constexpr float kMaxReductionMinDb = 0.0f;
constexpr float kMaxReductionMaxDb = 60.0f;
constexpr float kDefaultMaxReductionDb = 30.0f;
constexpr float kDefaultDereverb = 0.60f;
constexpr float kDefaultSmoothness = 0.35f;
constexpr float kDefaultAirPreserve = 0.70f;

inline float normToDb(double norm) {
    return kGainMinDb + static_cast<float>(norm) * (kGainMaxDb - kGainMinDb);
}

inline double dbToNorm(float db) {
    return static_cast<double>((db - kGainMinDb) / (kGainMaxDb - kGainMinDb));
}

inline float normToReductionDb(double norm) {
    return kMaxReductionMinDb + static_cast<float>(norm) * (kMaxReductionMaxDb - kMaxReductionMinDb);
}

inline double reductionDbToNorm(float db) {
    return static_cast<double>((db - kMaxReductionMinDb) / (kMaxReductionMaxDb - kMaxReductionMinDb));
}

inline float dbToLinear(float db) {
    return std::pow(10.0f, db / 20.0f);
}

inline int normToIndex(double norm, int count) {
    if (count <= 1) return 0;
    const int idx = static_cast<int>(std::lround(norm * static_cast<double>(count - 1)));
    return idx < 0 ? 0 : (idx >= count ? count - 1 : idx);
}

inline double indexToNorm(int idx, int count) {
    if (count <= 1) return 0.0;
    return static_cast<double>(idx) / static_cast<double>(count - 1);
}

constexpr Steinberg::int32 kStateMagic = 0x46445046; // 'FDPF'
constexpr Steinberg::int32 kStateVersion = 3;

} // namespace fast_dpdfnet::vst3
