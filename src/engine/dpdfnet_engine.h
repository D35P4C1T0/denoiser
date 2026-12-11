#pragma once

#include "dsp/fft.h"
#include "dsp/resampler.h"

#include <onnxruntime_c_api.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace fast_dpdfnet {

enum class ModelFormat {
    Unknown = 0,
    SeqBT, // fast-dpdfnet optimized dynamic-[B, T] or fixed-T QInt8 ("seq_bt_v1")
    T1     // drop-in T=1 optimized or upstream DPDFNet ("spec", "state_in")
};

struct ModelInfo {
    ModelFormat format = ModelFormat::Unknown;
    std::filesystem::path path;
    std::string profile;
    int sample_rate = 16000;
    int n_fft = 320;
    int hop_length = 160;
    int freq_bins = 161;
    int erb_bins = 32;
    int spec_bins = 96;
    int fixed_t = 0;            // SeqBT only: 0 = dynamic T, >0 = fixed T
    int state_size = 0;         // T1 only
    int spec_lookahead_frames = 4; // Complex STFT lookahead (mask_spec_buf=2 + df_spec_buf=2)
    int lookahead_frames = 5;      // Total time-domain lookahead (4 STFT frames + 1 OLA hop)
};

struct DenoiseParams {
    float input_gain_lin = 1.0f;
    float output_gain_lin = 1.0f;
    float wet_mix = 1.0f;           // 0..1 phase-aligned wet/dry blend
    float max_reduction_db = 30.0f; // 0..60 dB per-bin spectral attenuation floor (60 = unlimited)
    float smoothness = 0.35f;       // 0..1 asymmetric temporal gain smoothing
    float air_preserve = 0.70f;     // 0..1 high-band vocal air preservation when host_sr > model_sr
    bool bypass = false;
    float dereverb = 0.60f;
};

// Core ONNX inference + Vorbis STFT/ISTFT engine operating at the model's native sample rate.
// Supports both fast-dpdfnet Seq-BT (with stereo batching B=2 and multi-frame chunking T)
// and drop-in/upstream T=1 models (dpdfnet2, dpdfnet4, dpdfnet8, dpdfnet2_48khz_hr, baseline).
class DPDFNetEngine {
public:
    DPDFNetEngine() = default;
    ~DPDFNetEngine();

    DPDFNetEngine(const DPDFNetEngine&) = delete;
    DPDFNetEngine& operator=(const DPDFNetEngine&) = delete;

    bool loadModel(const std::filesystem::path& model_path, int intra_op_threads = 1, std::string* err_out = nullptr);
    bool isLoaded() const { return session_ != nullptr; }
    const ModelInfo& info() const { return info_; }

    // Allocate all runtime buffers for num_channels (e.g. 1 mono or 2 stereo) and requested_chunk_frames.
    // Call outside the real-time audio callback.
    void prepare(int num_channels, int requested_chunk_frames);
    void resetState();

    int numChannels() const { return num_channels_; }
    int chunkFrames() const { return chunk_frames_; }
    int chunkSamples() const { return chunk_frames_ * info_.hop_length; }
    int modelLookaheadSamples() const { return info_.lookahead_frames * info_.hop_length; }

    // Process exactly chunkSamples() samples per channel at info_.sample_rate.
    // Applies per-bin spectral max_reduction_db floor and asymmetric temporal gain smoothing
    // against the phase-aligned input spectrum before ISTFT.
    // Real-time safe (no heap allocations after prepare()).
    bool processChunk(
        const float* const* in_channels,
        float* const* out_channels,
        float max_reduction_db = 60.0f,
        float smoothness = 0.0f,
        float dereverb = 0.0f);

private:
    void releaseSession();
    void releaseTensors();
    void allocateTensors();
    void applySpectralPostControl(
        int ch,
        const float* spec_in_cur,
        float* spec_enh_inout,
        float max_reduction_db,
        float smoothness);
    bool processChunkSeqBT(
        const float* const* in_channels,
        float* const* out_channels,
        float max_reduction_db,
        float smoothness);
    bool processChunkT1(
        const float* const* in_channels,
        float* const* out_channels,
        float max_reduction_db,
        float smoothness);

    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    bool ort_acquired_ = false;
    OrtSession* session_ = nullptr;
    OrtMemoryInfo* mem_info_ = nullptr;

    ModelInfo info_;
    std::vector<float> vorbis_win_;
    std::vector<float> erb_fb_;    // [161 * 32] (SeqBT)
    std::vector<float> erb_init_;  // [32]
    std::vector<float> spec_init_; // [96]

    int num_channels_ = 0;
    int chunk_frames_ = 1;

    RealFFT fft_;
    std::vector<float> frame_buf_;
    std::vector<float> fft_buf_;
    std::vector<float> pwr_buf_;

    // Per-channel STFT/OLA tails
    std::vector<std::vector<float>> stft_tail_; // [B][n_fft - hop]
    std::vector<std::vector<float>> ola_tail_;  // [B][hop]

    // Per-channel input spectrum ring buffer (aligned to spec_lookahead_frames)
    // plus per-bin smoothed gain state for vocal-friendly attenuation limiting.
    std::vector<std::vector<float>> spec_hist_; // [B][spec_lookahead_frames * freq_bins * 2]
    std::vector<int> spec_hist_pos_;            // [B]
    std::vector<std::vector<float>> gain_smooth_; // [B][freq_bins]
    struct RoomEnvelope {
        float peak_power = 0.0f;
        float suppression = 0.0f;
        float update(const float* dry, const float* enhanced, size_t count);
    };
    std::vector<RoomEnvelope> room_envelopes_;
    float dereverb_ = 0.0f;

    // SeqBT state & pre-allocated I/O buffers
    std::vector<float> erb_st_;  // [B * 32]
    std::vector<float> spec_st_; // [B * 96]

    std::vector<float> bt_erb_feat_;    // [B, 1, T, 32]
    std::vector<float> bt_spec_feat_;   // [B, 2, T, 96]
    std::vector<float> bt_spec_scaled_; // [B, T, 161, 2]
    std::vector<float> bt_spec_e_;      // [B, T, 161, 2]

    // Double-buffered recurrent states for SeqBT (ping-ponged after each Run)
    std::vector<float> bt_state_in_[9];
    std::vector<float> bt_state_out_[9];
    OrtValue* bt_in_tensors_[12] = {};
    OrtValue* bt_out_tensors_[10] = {};

    // T1 per-channel state & I/O buffers
    std::vector<std::vector<float>> t1_states_; // [B][state_size]
    std::vector<float> t1_spec_in_;             // [1, 1, freq_bins, 2]
    std::vector<float> t1_spec_out_;            // [1, 1, freq_bins, 2]
    std::vector<float> t1_state_tmp_out_;       // [state_size]
    OrtValue* t1_spec_in_tensor_ = nullptr;
    OrtValue* t1_spec_out_tensor_ = nullptr;
    OrtValue* t1_state_out_tensor_ = nullptr;
    std::vector<OrtValue*> t1_state_in_tensors_; // [B]
};

// Complete DAW-ready streaming pipeline:
//   host_sr -> StreamingResampler -> FIFO -> DPDFNetEngine -> StreamingResampler -> host_sr
// with exact delay-compensated dry/wet blending, spectral max reduction, smoothing,
// high-band vocal air preservation, bypass, and smooth gain ramping.
class DenoiserPipeline {
public:
    DenoiserPipeline() = default;

    bool loadModel(const std::filesystem::path& model_path, int intra_op_threads = 1, std::string* err_out = nullptr);
    bool isLoaded() const { return engine_.isLoaded(); }
    const ModelInfo& modelInfo() const { return engine_.info(); }

    void prepare(double host_sample_rate, int num_channels, int max_block_size, int requested_chunk_frames);
    void reset();

    int latencySamples() const { return total_latency_samples_; }
    int effectiveChunkFrames() const { return engine_.chunkFrames(); }
    double hostSampleRate() const { return host_sample_rate_; }
    int numChannels() const { return num_channels_; }

    // Real-time safe processing for arbitrary block sizes.
    void process(
        const float* const* in_channels,
        float* const* out_channels,
        int num_samples,
        const DenoiseParams& params);

    // Backwards-compatible convenience overload
    void process(
        const float* const* in_channels,
        float* const* out_channels,
        int num_samples,
        float input_gain_lin,
        float output_gain_lin,
        float wet_mix,
        bool bypass) {
        DenoiseParams p;
        p.input_gain_lin = input_gain_lin;
        p.output_gain_lin = output_gain_lin;
        p.wet_mix = wet_mix;
        p.max_reduction_db = 60.0f;
        p.smoothness = 0.0f;
        p.air_preserve = 0.0f;
        p.dereverb = 0.0f;
        p.bypass = bypass;
        process(in_channels, out_channels, num_samples, p);
    }

private:
    struct RingFIFO {
        std::vector<float> buf;
        int read_pos = 0;
        int write_pos = 0;
        int count = 0;
        int capacity = 0;

        void allocate(int cap);
        void clear();
        void pushZeros(int n);
        void push(const float* data, int n);
        void pop(float* dst, int n);
        int size() const { return count; }
    };

    // Simple 2nd-order Butterworth high-pass biquad for vocal air band extraction (> 0.45 * model_sr)
    struct BiquadHPF {
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        float a1 = 0.0f, a2 = 0.0f;
        float z1 = 0.0f, z2 = 0.0f;

        void configure(double sample_rate, double cutoff_hz);
        void reset() { z1 = 0.0f; z2 = 0.0f; }
        inline float tick(float x) {
            const float y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        }
    };

    void processSubBlock(
        const float* const* in_channels,
        float* const* out_channels,
        int offset,
        int count,
        const DenoiseParams& params);

    DPDFNetEngine engine_;
    StreamingResampler down_resampler_;
    StreamingResampler up_resampler_;

    double host_sample_rate_ = 48000.0;
    int num_channels_ = 2;
    int max_block_size_ = 1024;
    int priming_samples_ = 0;
    int total_latency_samples_ = 0;
    bool has_air_band_ = false;

    // Pre-allocated scratch buffers (planar per channel)
    std::vector<std::vector<float>> gain_in_buf_;
    std::vector<std::vector<float>> resampled_in_buf_;
    std::vector<std::vector<float>> model_chunk_in_;
    std::vector<std::vector<float>> model_chunk_out_;
    std::vector<std::vector<float>> resampled_out_buf_;
    std::vector<std::vector<float>> wet_out_buf_;
    std::vector<std::vector<float>> dry_delayed_buf_;

    std::vector<const float*> ptr_in_const_;
    std::vector<float*> ptr_in_mut_;
    std::vector<const float*> ptr_model_in_const_;
    std::vector<float*> ptr_model_out_mut_;
    std::vector<const float*> ptr_model_out_const_;
    std::vector<float*> ptr_resamp_in_mut_;
    std::vector<float*> ptr_resamp_out_mut_;

    std::vector<RingFIFO> model_in_fifo_;
    std::vector<RingFIFO> host_out_fifo_;
    std::vector<RingFIFO> dry_delay_fifo_;

    // High-band air preservation filters & envelope followers (when host_sr > model_sr)
    std::vector<BiquadHPF> air_hpf_1_;
    std::vector<BiquadHPF> air_hpf_2_; // Cascaded 24 dB/oct Linkwitz-Riley HPF
    std::vector<float> env_dry_low_;
    std::vector<float> env_wet_low_;
    std::vector<float> air_gain_smooth_;
    float env_atk_coeff_ = 0.0f;
    float env_rel_coeff_ = 0.0f;

    // Smoothed parameter states to avoid zipper noise
    float cur_in_gain_ = 1.0f;
    float cur_out_gain_ = 1.0f;
    float cur_mix_ = 1.0f;
    float cur_air_ = 0.7f;
    float cur_bypass_fade_ = 0.0f; // 0 = active, 1 = bypassed
    bool params_initialized_ = false;
};

} // namespace fast_dpdfnet
