#pragma once

#include "engine/dpdfnet_engine.h"
#include "engine/model_discovery.h"
#include "vst3/plugin_ids.h"

#include "public.sdk/source/vst/vstaudioeffect.h"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fast_dpdfnet::vst3 {

class FastDPDFNetProcessor : public Steinberg::Vst::AudioEffect {
public:
    FastDPDFNetProcessor();
    ~FastDPDFNetProcessor() override;

    static Steinberg::FUnknown* createInstance(void*) {
        return static_cast<Steinberg::Vst::IAudioProcessor*>(new FastDPDFNetProcessor());
    }

    Steinberg::tresult PLUGIN_API initialize(Steinberg::FUnknown* context) override;
    Steinberg::tresult PLUGIN_API terminate() override;
    Steinberg::tresult PLUGIN_API setActive(Steinberg::TBool state) override;
    Steinberg::tresult PLUGIN_API setupProcessing(Steinberg::Vst::ProcessSetup& newSetup) override;
    Steinberg::tresult PLUGIN_API canProcessSampleSize(Steinberg::int32 symbolicSampleSize) override;
    Steinberg::tresult PLUGIN_API setBusArrangements(
        Steinberg::Vst::SpeakerArrangement* inputs, Steinberg::int32 numIns,
        Steinberg::Vst::SpeakerArrangement* outputs, Steinberg::int32 numOuts) override;
    Steinberg::tresult PLUGIN_API process(Steinberg::Vst::ProcessData& data) override;
    Steinberg::tresult PLUGIN_API setState(Steinberg::IBStream* state) override;
    Steinberg::tresult PLUGIN_API getState(Steinberg::IBStream* state) override;
    Steinberg::uint32 PLUGIN_API getLatencySamples() override;
    Steinberg::uint32 PLUGIN_API getTailSamples() override;

private:
    void startWorker();
    void stopWorker();
    void workerLoop();
    void requestAsyncReconfigure();
    void buildPipelineSync();
    std::shared_ptr<DenoiserPipeline> createConfiguredPipeline(int model_idx, int chunk_mode_idx, double sr, int channels, int max_block);
    void notifyLatencyChanged();

    std::vector<DiscoveredModel> models_;

    // Parameters (atomic for lock-free audio thread reads)
    std::atomic<bool> bypass_{false};
    std::atomic<float> mix_{1.0f};
    std::atomic<float> input_gain_norm_{0.5f};
    std::atomic<float> output_gain_norm_{0.5f};
    std::atomic<float> max_reduction_norm_{static_cast<float>(reductionDbToNorm(kDefaultMaxReductionDb))};
    std::atomic<float> smoothness_{kDefaultSmoothness};
    std::atomic<float> air_preserve_{kDefaultAirPreserve};
    std::atomic<float> dereverb_{kDefaultDereverb};
    std::atomic<int> chunk_mode_idx_{2}; // Default: 40 ms (Balanced)
    std::atomic<int> model_idx_{0};
    std::atomic<int> reported_latency_{0};

    // Processing setup
    double sample_rate_ = 48000.0;
    int max_block_size_ = 1024;
    int num_channels_ = 2;
    bool is_active_ = false;

    // Active pipeline owned by audio thread once installed
    std::shared_ptr<DenoiserPipeline> active_pipeline_;

    // Non-blocking handoff from background loader thread -> audio thread
    std::mutex pending_mutex_;
    std::shared_ptr<DenoiserPipeline> pending_pipeline_;
    bool has_pending_pipeline_ = false;

    // Background model loader thread
    std::mutex worker_mutex_;
    std::condition_variable worker_cv_;
    bool worker_stop_ = false;
    bool worker_reconfigure_ = false;
    uint64_t reconfigure_gen_ = 0;
    std::thread worker_thread_;

    // 64-bit -> 32-bit scratch buffers (allocated in setupProcessing, never in process)
    std::vector<float> scratch_in_[2];
    std::vector<float> scratch_out_[2];
};

} // namespace fast_dpdfnet::vst3
