#include "vst3/controller.h"

#include "base/source/fstreamer.h"
#include "base/source/fstring.h"
#include "pluginterfaces/base/ustring.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace fast_dpdfnet::vst3 {

using namespace Steinberg;
using namespace Steinberg::Vst;

namespace {

class PercentageParameter : public Parameter {
public:
    PercentageParameter(const TChar* title, ParamID tag, const TChar* units = STR16("%"), ParamValue defaultVal = 1.0)
        : Parameter(title, tag, units, defaultVal, 0, ParameterInfo::kCanAutomate) {}

    void toString(ParamValue normValue, String128 string) const override {
        char text[32];
        std::snprintf(text, sizeof(text), "%.1f", normValue * 100.0);
        Steinberg::UString(string, 128).fromAscii(text);
    }

    bool fromString(const TChar* string, ParamValue& normValue) const override {
        String str(string);
        double val = 0.0;
        if (str.scanFloat(val)) {
            normValue = std::clamp(val / 100.0, 0.0, 1.0);
            return true;
        }
        return false;
    }
};

class GainDbParameter : public Parameter {
public:
    GainDbParameter(const TChar* title, ParamID tag)
        : Parameter(title, tag, STR16("dB"), 0.5, 0, ParameterInfo::kCanAutomate) {}

    void toString(ParamValue normValue, String128 string) const override {
        char text[32];
        std::snprintf(text, sizeof(text), "%+.1f", static_cast<double>(normToDb(normValue)));
        Steinberg::UString(string, 128).fromAscii(text);
    }

    bool fromString(const TChar* string, ParamValue& normValue) const override {
        String str(string);
        double val = 0.0;
        if (str.scanFloat(val)) {
            normValue = std::clamp(dbToNorm(static_cast<float>(val)), 0.0, 1.0);
            return true;
        }
        return false;
    }
};

class MaxReductionDbParameter : public Parameter {
public:
    MaxReductionDbParameter(const TChar* title, ParamID tag)
        : Parameter(title, tag, STR16("dB"), reductionDbToNorm(kDefaultMaxReductionDb), 0, ParameterInfo::kCanAutomate) {}

    void toString(ParamValue normValue, String128 string) const override {
        const float db = normToReductionDb(normValue);
        char text[32];
        if (db >= 59.5f) {
            std::snprintf(text, sizeof(text), "60.0 (Max)");
        } else {
            std::snprintf(text, sizeof(text), "%.1f", static_cast<double>(db));
        }
        Steinberg::UString(string, 128).fromAscii(text);
    }

    bool fromString(const TChar* string, ParamValue& normValue) const override {
        String str(string);
        double val = 0.0;
        if (str.scanFloat(val)) {
            normValue = std::clamp(reductionDbToNorm(static_cast<float>(val)), 0.0, 1.0);
            return true;
        }
        return false;
    }
};

} // namespace

tresult PLUGIN_API FastDPDFNetController::initialize(FUnknown* context) {
    tresult res = EditController::initialize(context);
    if (res != kResultOk) {
        return res;
    }

    models_ = discoverAvailableModels();

    // 1. Bypass
    auto* bypass_param = new StringListParameter(
        STR16("Bypass"), kParamBypass, nullptr,
        ParameterInfo::kCanAutomate | ParameterInfo::kIsBypass);
    bypass_param->appendString(STR16("Off"));
    bypass_param->appendString(STR16("On"));
    bypass_param->getInfo().defaultNormalizedValue = 0.0;
    bypass_param->setNormalized(0.0);
    parameters.addParameter(bypass_param);

    parameters.addParameter(new MaxReductionDbParameter(STR16("Max Reduction"), kParamMaxReduction));
    parameters.addParameter(new PercentageParameter(STR16("De-reverb"), kParamDereverb, STR16("%"), kDefaultDereverb));

    // 3. Smoothness (0..100%, default 35% for natural vocal breaths/tails)
    parameters.addParameter(new PercentageParameter(STR16("Smoothness"), kParamSmoothness, STR16("%"), kDefaultSmoothness));

    // 4. Dry/Wet Mix (0..100%, default 100% Wet, phase-aligned)
    parameters.addParameter(new PercentageParameter(STR16("Mix"), kParamMix, STR16("%"), 1.0));

    // 5. Air Preserve (0..100%, default 70% for >7 kHz vocal sheen on 16 kHz models)
    parameters.addParameter(new PercentageParameter(STR16("Air Preserve"), kParamAirPreserve, STR16("%"), kDefaultAirPreserve));

    // 6. Input Gain (-24..+24 dB, default 0 dB)
    parameters.addParameter(new GainDbParameter(STR16("Input Gain"), kParamInputGain));

    // 7. Output Gain (-24..+24 dB, default 0 dB)
    parameters.addParameter(new GainDbParameter(STR16("Output Gain"), kParamOutputGain));

    // 8. Chunk Latency Mode (10 / 20 / 40 / 100 ms)
    auto* chunk_param = new StringListParameter(
        STR16("Chunk Latency"), kParamChunkMode, nullptr,
        ParameterInfo::kCanAutomate | ParameterInfo::kIsList);
    for (int i = 0; i < kNumChunkModes; ++i) {
        String128 ustr;
        Steinberg::UString(ustr, 128).fromAscii(kChunkModeLabels[i]);
        chunk_param->appendString(ustr);
    }
    const double default_chunk_norm = indexToNorm(2, kNumChunkModes); // Default: 40 ms (Balanced)
    chunk_param->getInfo().defaultNormalizedValue = default_chunk_norm;
    chunk_param->setNormalized(default_chunk_norm);
    parameters.addParameter(chunk_param);

    // 9. Model Selection (auto-discovered .onnx files)
    auto* model_param = new StringListParameter(
        STR16("Model"), kParamModel, nullptr,
        ParameterInfo::kCanAutomate | ParameterInfo::kIsList);
    if (models_.empty()) {
        model_param->appendString(STR16("No .onnx model found"));
    } else {
        for (const auto& m : models_) {
            String128 ustr;
            Steinberg::UString(ustr, 128).fromAscii(m.display_name.c_str());
            model_param->appendString(ustr);
        }
    }
    model_param->setNormalized(0.0);
    parameters.addParameter(model_param);

    return kResultOk;
}

tresult PLUGIN_API FastDPDFNetController::setComponentState(IBStream* state) {
    if (!state) return kResultFalse;

    IBStreamer streamer(state, kLittleEndian);
    int32 magic = 0;
    int32 version = 0;
    if (!streamer.readInt32(magic) || magic != kStateMagic) {
        return kResultFalse;
    }
    if (!streamer.readInt32(version) || version < 1) {
        return kResultFalse;
    }

    int32 saved_bypass = 0;
    double saved_mix = 1.0;
    double saved_in_gain = 0.5;
    double saved_out_gain = 0.5;
    int32 saved_chunk_idx = 2;
    int32 name_len = 0;

    if (!streamer.readInt32(saved_bypass) ||
        !streamer.readDouble(saved_mix) ||
        !streamer.readDouble(saved_in_gain) ||
        !streamer.readDouble(saved_out_gain) ||
        !streamer.readInt32(saved_chunk_idx) ||
        !streamer.readInt32(name_len)) {
        return kResultFalse;
    }

    std::string saved_model_name;
    if (name_len > 0 && name_len < 4096) {
        saved_model_name.resize(static_cast<size_t>(name_len));
        if (streamer.readRaw(saved_model_name.data(), name_len) != name_len) {
            return kResultFalse;
        }
    }

    double saved_max_red = reductionDbToNorm(12.0f);
    double saved_smooth = static_cast<double>(kDefaultSmoothness);
    double saved_air = static_cast<double>(kDefaultAirPreserve);
    if (version >= 2) {
        if (!streamer.readDouble(saved_max_red) ||
            !streamer.readDouble(saved_smooth) ||
            !streamer.readDouble(saved_air)) {
            return kResultFalse;
        }
    }

    double saved_dereverb = 0.0;
    if (version >= 3 && !streamer.readDouble(saved_dereverb)) return kResultFalse;
    setParamNormalized(kParamDereverb, std::clamp(saved_dereverb, 0.0, 1.0));
    setParamNormalized(kParamBypass, saved_bypass != 0 ? 1.0 : 0.0);
    setParamNormalized(kParamMix, std::clamp(saved_mix, 0.0, 1.0));
    setParamNormalized(kParamInputGain, std::clamp(saved_in_gain, 0.0, 1.0));
    setParamNormalized(kParamOutputGain, std::clamp(saved_out_gain, 0.0, 1.0));
    setParamNormalized(kParamMaxReduction, std::clamp(saved_max_red, 0.0, 1.0));
    setParamNormalized(kParamSmoothness, std::clamp(saved_smooth, 0.0, 1.0));
    setParamNormalized(kParamAirPreserve, std::clamp(saved_air, 0.0, 1.0));
    setParamNormalized(kParamChunkMode, indexToNorm(std::clamp<int>(saved_chunk_idx, 0, kNumChunkModes - 1), kNumChunkModes));

    int resolved_model_idx = 0;
    if (!saved_model_name.empty()) {
        for (size_t i = 0; i < models_.size(); ++i) {
            if (models_[i].path.filename().string() == saved_model_name) {
                resolved_model_idx = static_cast<int>(i);
                break;
            }
        }
    }
    setParamNormalized(kParamModel, indexToNorm(resolved_model_idx, std::max(1, static_cast<int>(models_.size()))));
    return kResultOk;
}

tresult PLUGIN_API FastDPDFNetController::notify(IMessage* message) {
    if (message && std::strcmp(message->getMessageID(), "LatencyChanged") == 0) {
        if (componentHandler) {
            componentHandler->restartComponent(kLatencyChanged);
        }
        return kResultOk;
    }
    return EditController::notify(message);
}

} // namespace fast_dpdfnet::vst3
