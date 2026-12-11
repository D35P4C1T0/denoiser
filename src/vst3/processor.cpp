#include "vst3/processor.h"

#include "base/source/fstreamer.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/vstspeaker.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fast_dpdfnet::vst3 {

using namespace Steinberg;
using namespace Steinberg::Vst;

FastDPDFNetProcessor::FastDPDFNetProcessor() {
    setControllerClass(kControllerUID);
}

FastDPDFNetProcessor::~FastDPDFNetProcessor() {
    stopWorker();
}

tresult PLUGIN_API FastDPDFNetProcessor::initialize(FUnknown* context) {
    tresult res = AudioEffect::initialize(context);
    if (res != kResultOk) {
        return res;
    }

    addAudioInput(STR16("Audio Input"), SpeakerArr::kStereo);
    addAudioOutput(STR16("Audio Output"), SpeakerArr::kStereo);

    models_ = discoverAvailableModels();
    startWorker();
    return kResultOk;
}

tresult PLUGIN_API FastDPDFNetProcessor::terminate() {
    stopWorker();
    active_pipeline_.reset();
    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        pending_pipeline_.reset();
        has_pending_pipeline_ = false;
    }
    return AudioEffect::terminate();
}

void FastDPDFNetProcessor::startWorker() {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    if (worker_thread_.joinable()) {
        return;
    }
    worker_stop_ = false;
    worker_reconfigure_ = false;
    worker_thread_ = std::thread(&FastDPDFNetProcessor::workerLoop, this);
}

void FastDPDFNetProcessor::stopWorker() {
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_stop_ = true;
    }
    worker_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void FastDPDFNetProcessor::requestAsyncReconfigure() {
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_reconfigure_ = true;
        ++reconfigure_gen_;
    }
    worker_cv_.notify_one();
}

std::shared_ptr<DenoiserPipeline> FastDPDFNetProcessor::createConfiguredPipeline(
    int model_idx, int chunk_mode_idx, double sr, int channels, int max_block) {
    auto pipe = std::make_shared<DenoiserPipeline>();
    if (!models_.empty()) {
        const int idx = std::clamp(model_idx, 0, static_cast<int>(models_.size()) - 1);
        std::string err;
        (void)pipe->loadModel(models_[static_cast<size_t>(idx)].path, 1, &err);
    }
    const int cm = std::clamp(chunk_mode_idx, 0, kNumChunkModes - 1);
    pipe->prepare(sr, channels, max_block, kChunkModeFrames[cm]);
    return pipe;
}

void FastDPDFNetProcessor::workerLoop() {
    for (;;) {
        int m_idx = 0;
        int c_idx = 0;
        double sr = 48000.0;
        int ch = 2;
        int max_blk = 1024;
        uint64_t gen = 0;

        {
            std::unique_lock<std::mutex> lock(worker_mutex_);
            worker_cv_.wait(lock, [this]() { return worker_stop_ || worker_reconfigure_; });
            if (worker_stop_) {
                return;
            }
            worker_reconfigure_ = false;
            gen = reconfigure_gen_;
            m_idx = model_idx_.load(std::memory_order_relaxed);
            c_idx = chunk_mode_idx_.load(std::memory_order_relaxed);
            sr = sample_rate_;
            ch = num_channels_;
            max_blk = max_block_size_;
        }

        auto pipe = createConfiguredPipeline(m_idx, c_idx, sr, ch, max_blk);

        // Discard if superseded by a newer request
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            if (worker_stop_) return;
            if (gen != reconfigure_gen_) continue;
        }

        const int new_lat = pipe->latencySamples();
        const int old_lat = reported_latency_.exchange(new_lat, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lock(pending_mutex_);
            pending_pipeline_ = std::move(pipe);
            has_pending_pipeline_ = true;
        }

        if (new_lat != old_lat) {
            notifyLatencyChanged();
        }
    }
}

void FastDPDFNetProcessor::buildPipelineSync() {
    const int m_idx = model_idx_.load(std::memory_order_relaxed);
    const int c_idx = chunk_mode_idx_.load(std::memory_order_relaxed);
    auto pipe = createConfiguredPipeline(m_idx, c_idx, sample_rate_, num_channels_, max_block_size_);
    const int new_lat = pipe->latencySamples();
    const int old_lat = reported_latency_.exchange(new_lat, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        pending_pipeline_.reset();
        has_pending_pipeline_ = false;
    }
    active_pipeline_ = std::move(pipe);

    if (new_lat != old_lat && is_active_) {
        notifyLatencyChanged();
    }
}

void FastDPDFNetProcessor::notifyLatencyChanged() {
    if (IPtr<IMessage> msg = owned(allocateMessage())) {
        msg->setMessageID("LatencyChanged");
        sendMessage(msg);
    }
}

tresult PLUGIN_API FastDPDFNetProcessor::setBusArrangements(
    SpeakerArrangement* inputs, int32 numIns,
    SpeakerArrangement* outputs, int32 numOuts) {
    if (numIns == 1 && numOuts == 1) {
        if ((inputs[0] == SpeakerArr::kMono && outputs[0] == SpeakerArr::kMono) ||
            (inputs[0] == SpeakerArr::kStereo && outputs[0] == SpeakerArr::kStereo)) {
            num_channels_ = (inputs[0] == SpeakerArr::kMono) ? 1 : 2;
            return AudioEffect::setBusArrangements(inputs, numIns, outputs, numOuts);
        }
    }
    return kResultFalse;
}

tresult PLUGIN_API FastDPDFNetProcessor::canProcessSampleSize(int32 symbolicSampleSize) {
    if (symbolicSampleSize == kSample32 || symbolicSampleSize == kSample64) {
        return kResultTrue;
    }
    return kResultFalse;
}

tresult PLUGIN_API FastDPDFNetProcessor::setupProcessing(ProcessSetup& newSetup) {
    sample_rate_ = newSetup.sampleRate > 0.0 ? newSetup.sampleRate : 48000.0;
    max_block_size_ = newSetup.maxSamplesPerBlock > 0 ? newSetup.maxSamplesPerBlock : 1024;

    SpeakerArrangement arr = SpeakerArr::kStereo;
    if (getBusArrangement(kInput, 0, arr) == kResultOk) {
        num_channels_ = (arr == SpeakerArr::kMono) ? 1 : 2;
    }

    for (int ch = 0; ch < 2; ++ch) {
        scratch_in_[ch].assign(static_cast<size_t>(max_block_size_), 0.0f);
        scratch_out_[ch].assign(static_cast<size_t>(max_block_size_), 0.0f);
    }

    return AudioEffect::setupProcessing(newSetup);
}

tresult PLUGIN_API FastDPDFNetProcessor::setActive(TBool state) {
    is_active_ = (state != 0);
    if (is_active_) {
        SpeakerArrangement arr = SpeakerArr::kStereo;
        if (getBusArrangement(kInput, 0, arr) == kResultOk) {
            num_channels_ = (arr == SpeakerArr::kMono) ? 1 : 2;
        }
        buildPipelineSync();
    } else if (active_pipeline_) {
        active_pipeline_->reset();
    }
    return AudioEffect::setActive(state);
}

uint32 PLUGIN_API FastDPDFNetProcessor::getLatencySamples() {
    return static_cast<uint32>(std::max(0, reported_latency_.load(std::memory_order_relaxed)));
}

uint32 PLUGIN_API FastDPDFNetProcessor::getTailSamples() {
    return static_cast<uint32>(std::max(0, reported_latency_.load(std::memory_order_relaxed)));
}

tresult PLUGIN_API FastDPDFNetProcessor::process(ProcessData& data) {
    // 1. Handle parameter changes (even when numSamples == 0 for DAW flush)
    bool needs_reconfigure = false;
    if (data.inputParameterChanges) {
        const int32 num_params = data.inputParameterChanges->getParameterCount();
        for (int32 i = 0; i < num_params; ++i) {
            IParamValueQueue* q = data.inputParameterChanges->getParameterData(i);
            if (!q) continue;
            const int32 num_pts = q->getPointCount();
            if (num_pts <= 0) continue;

            int32 sample_offset = 0;
            ParamValue val = 0.0;
            if (q->getPoint(num_pts - 1, sample_offset, val) != kResultTrue) {
                continue;
            }

            switch (q->getParameterId()) {
                case kParamBypass:
                    bypass_.store(val >= 0.5, std::memory_order_relaxed);
                    break;
                case kParamMix:
                    mix_.store(static_cast<float>(std::clamp(val, 0.0, 1.0)), std::memory_order_relaxed);
                    break;
                case kParamInputGain:
                    input_gain_norm_.store(static_cast<float>(std::clamp(val, 0.0, 1.0)), std::memory_order_relaxed);
                    break;
                case kParamOutputGain:
                    output_gain_norm_.store(static_cast<float>(std::clamp(val, 0.0, 1.0)), std::memory_order_relaxed);
                    break;
                case kParamMaxReduction:
                    max_reduction_norm_.store(static_cast<float>(std::clamp(val, 0.0, 1.0)), std::memory_order_relaxed);
                    break;
                case kParamSmoothness:
                    smoothness_.store(static_cast<float>(std::clamp(val, 0.0, 1.0)), std::memory_order_relaxed);
                    break;
                case kParamAirPreserve:
                    air_preserve_.store(static_cast<float>(std::clamp(val, 0.0, 1.0)), std::memory_order_relaxed);
                    break;
                case kParamDereverb:
                    dereverb_.store(static_cast<float>(std::clamp(val, 0.0, 1.0)), std::memory_order_relaxed);
                    break;
                case kParamChunkMode: {
                    const int next_idx = normToIndex(val, kNumChunkModes);
                    if (chunk_mode_idx_.exchange(next_idx, std::memory_order_relaxed) != next_idx) {
                        needs_reconfigure = true;
                    }
                    break;
                }
                case kParamModel: {
                    const int count = std::max(1, static_cast<int>(models_.size()));
                    const int next_idx = normToIndex(val, count);
                    if (model_idx_.exchange(next_idx, std::memory_order_relaxed) != next_idx) {
                        needs_reconfigure = true;
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }

    if (needs_reconfigure && is_active_) {
        requestAsyncReconfigure();
    }

    // Non-blocking pickup of newly loaded pipeline from background thread
    {
        std::unique_lock<std::mutex> lock(pending_mutex_, std::try_to_lock);
        if (lock.owns_lock() && has_pending_pipeline_) {
            active_pipeline_ = std::move(pending_pipeline_);
            has_pending_pipeline_ = false;
        }
    }

    if (data.numInputs == 0 || data.numOutputs == 0 || data.numSamples <= 0) {
        return kResultOk;
    }

    AudioBusBuffers& in_bus = data.inputs[0];
    AudioBusBuffers& out_bus = data.outputs[0];
    const int ch_count = std::min({in_bus.numChannels, out_bus.numChannels, num_channels_, 2});
    if (ch_count <= 0) {
        return kResultOk;
    }

    const int num_samples = data.numSamples;
    DenoiseParams params;
    params.input_gain_lin = dbToLinear(normToDb(input_gain_norm_.load(std::memory_order_relaxed)));
    params.output_gain_lin = dbToLinear(normToDb(output_gain_norm_.load(std::memory_order_relaxed)));
    params.wet_mix = mix_.load(std::memory_order_relaxed);
    params.max_reduction_db = normToReductionDb(max_reduction_norm_.load(std::memory_order_relaxed));
    params.smoothness = smoothness_.load(std::memory_order_relaxed);
    params.air_preserve = air_preserve_.load(std::memory_order_relaxed);
    params.dereverb = dereverb_.load(std::memory_order_relaxed);
    params.bypass = bypass_.load(std::memory_order_relaxed);

    // Clear output silence flags (denoiser has lookahead/tail)
    out_bus.silenceFlags = 0;

    if (data.symbolicSampleSize == kSample32) {
        if (!in_bus.channelBuffers32 || !out_bus.channelBuffers32) {
            return kResultOk;
        }
        const float* in_ptrs[2] = {};
        float* out_ptrs[2] = {};
        for (int c = 0; c < ch_count; ++c) {
            in_ptrs[c] = in_bus.channelBuffers32[c];
            out_ptrs[c] = out_bus.channelBuffers32[c];
        }

        if (active_pipeline_) {
            active_pipeline_->process(in_ptrs, out_ptrs, num_samples, params);
        } else {
            for (int c = 0; c < ch_count; ++c) {
                if (in_ptrs[c] != out_ptrs[c]) {
                    std::memcpy(out_ptrs[c], in_ptrs[c], static_cast<size_t>(num_samples) * sizeof(float));
                }
            }
        }
    } else if (data.symbolicSampleSize == kSample64) {
        if (!in_bus.channelBuffers64 || !out_bus.channelBuffers64) {
            return kResultOk;
        }
        int offset = 0;
        while (offset < num_samples) {
            const int block = std::min(num_samples - offset, max_block_size_);
            const float* in_ptrs[2] = {};
            float* out_ptrs[2] = {};
            for (int c = 0; c < ch_count; ++c) {
                const double* src = in_bus.channelBuffers64[c] + offset;
                float* tmp_in = scratch_in_[c].data();
                for (int i = 0; i < block; ++i) {
                    tmp_in[i] = static_cast<float>(src[i]);
                }
                in_ptrs[c] = tmp_in;
                out_ptrs[c] = scratch_out_[c].data();
            }

            if (active_pipeline_) {
                active_pipeline_->process(in_ptrs, out_ptrs, block, params);
            } else {
                for (int c = 0; c < ch_count; ++c) {
                    std::memcpy(out_ptrs[c], in_ptrs[c], static_cast<size_t>(block) * sizeof(float));
                }
            }

            for (int c = 0; c < ch_count; ++c) {
                double* dst = out_bus.channelBuffers64[c] + offset;
                const float* tmp_out = scratch_out_[c].data();
                for (int i = 0; i < block; ++i) {
                    dst[i] = static_cast<double>(tmp_out[i]);
                }
            }
            offset += block;
        }
    }

    return kResultOk;
}

tresult PLUGIN_API FastDPDFNetProcessor::setState(IBStream* state) {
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
    dereverb_.store(static_cast<float>(std::clamp(saved_dereverb, 0.0, 1.0)), std::memory_order_relaxed);
    bypass_.store(saved_bypass != 0, std::memory_order_relaxed);
    mix_.store(static_cast<float>(std::clamp(saved_mix, 0.0, 1.0)), std::memory_order_relaxed);
    input_gain_norm_.store(static_cast<float>(std::clamp(saved_in_gain, 0.0, 1.0)), std::memory_order_relaxed);
    output_gain_norm_.store(static_cast<float>(std::clamp(saved_out_gain, 0.0, 1.0)), std::memory_order_relaxed);
    max_reduction_norm_.store(static_cast<float>(std::clamp(saved_max_red, 0.0, 1.0)), std::memory_order_relaxed);
    smoothness_.store(static_cast<float>(std::clamp(saved_smooth, 0.0, 1.0)), std::memory_order_relaxed);
    air_preserve_.store(static_cast<float>(std::clamp(saved_air, 0.0, 1.0)), std::memory_order_relaxed);
    chunk_mode_idx_.store(std::clamp<int>(saved_chunk_idx, 0, kNumChunkModes - 1), std::memory_order_relaxed);

    int resolved_model_idx = 0;
    if (!saved_model_name.empty()) {
        for (size_t i = 0; i < models_.size(); ++i) {
            if (models_[i].path.filename().string() == saved_model_name) {
                resolved_model_idx = static_cast<int>(i);
                break;
            }
        }
    }
    model_idx_.store(resolved_model_idx, std::memory_order_relaxed);

    if (is_active_) {
        requestAsyncReconfigure();
    }
    return kResultOk;
}

tresult PLUGIN_API FastDPDFNetProcessor::getState(IBStream* state) {
    if (!state) return kResultFalse;

    IBStreamer streamer(state, kLittleEndian);
    streamer.writeInt32(kStateMagic);
    streamer.writeInt32(kStateVersion);
    streamer.writeInt32(bypass_.load(std::memory_order_relaxed) ? 1 : 0);
    streamer.writeDouble(static_cast<double>(mix_.load(std::memory_order_relaxed)));
    streamer.writeDouble(static_cast<double>(input_gain_norm_.load(std::memory_order_relaxed)));
    streamer.writeDouble(static_cast<double>(output_gain_norm_.load(std::memory_order_relaxed)));
    streamer.writeInt32(static_cast<int32>(chunk_mode_idx_.load(std::memory_order_relaxed)));

    std::string model_name;
    const int idx = model_idx_.load(std::memory_order_relaxed);
    if (!models_.empty() && idx >= 0 && idx < static_cast<int>(models_.size())) {
        model_name = models_[static_cast<size_t>(idx)].path.filename().string();
    }
    streamer.writeInt32(static_cast<int32>(model_name.size()));
    if (!model_name.empty()) {
        streamer.writeRaw(model_name.data(), static_cast<int32>(model_name.size()));
    }
    streamer.writeDouble(static_cast<double>(max_reduction_norm_.load(std::memory_order_relaxed)));
    streamer.writeDouble(static_cast<double>(smoothness_.load(std::memory_order_relaxed)));
    streamer.writeDouble(static_cast<double>(air_preserve_.load(std::memory_order_relaxed)));
    streamer.writeDouble(static_cast<double>(dereverb_.load(std::memory_order_relaxed)));
    return kResultOk;
}

} // namespace fast_dpdfnet::vst3
