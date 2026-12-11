#pragma once

#include <cstddef>
#include <vector>

namespace fast_dpdfnet {

// Real-time-safe streaming polyphase Kaiser-windowed sinc FIR resampler.
// Supports arbitrary sample-rate conversions (e.g. 48k<->16k, 44.1k<->16k, 96k<->16k, 8k<->16k)
// with zero heap allocations during process() and deterministic group delay reporting.
class StreamingResampler {
public:
    StreamingResampler() = default;

    void prepare(double input_rate, double output_rate, int num_channels);
    void reset();

    bool isBypass() const { return is_bypass_; }
    double inputRate() const { return in_rate_; }
    double outputRate() const { return out_rate_; }

    // Exact filter group delay measured in input samples (and output samples).
    // Because in[0] enters at virtual index taps_ and tap center is at (taps_/2 - 1),
    // an impulse at in[0] peaks at pos = taps_/2 + 1 input samples.
    double latencyInputSamples() const { return is_bypass_ ? 0.0 : static_cast<double>(taps_ / 2 + 1); }
    double latencyOutputSamples() const { return latencyInputSamples() * (out_rate_ / in_rate_); }

    // Maximum number of output samples that can be produced from num_in input samples.
    int maxOutputFrames(int num_in) const;

    // Resample a single channel `ch` from `in` (num_in samples) into `out` (capacity max_out).
    // Returns number of output samples written. All channels advance together if called per channel
    // with identical num_in; prefer processPlanar() for multi-channel audio.
    int processChannel(int ch, const float* in, int num_in, float* out, int max_out);

    // Resample all prepared channels together. `in_ptrs` and `out_ptrs` each have `num_channels_` pointers.
    int processPlanar(const float* const* in_ptrs, int num_in, float* const* out_ptrs, int max_out);

private:
    static double besselI0(double x);

    static constexpr int kNumPhases = 512;

    double in_rate_ = 16000.0;
    double out_rate_ = 16000.0;
    double step_ = 1.0; // input samples per output sample (in_rate / out_rate)
    int num_channels_ = 0;
    int taps_ = 0;
    bool is_bypass_ = true;

    // Polyphase table: (kNumPhases + 1) x taps_
    // Phase p corresponds to fractional offset f = p / kNumPhases in [0, 1].
    std::vector<float> polyphase_;

    // Per-channel state
    std::vector<std::vector<float>> history_; // [ch][taps_ + max_block] ring/shift buffer
    std::vector<double> phase_;               // [ch] fractional position in [0, step_) relative to current input
};

} // namespace fast_dpdfnet
