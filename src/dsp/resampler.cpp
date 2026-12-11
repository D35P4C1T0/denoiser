#include "dsp/resampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace fast_dpdfnet {

namespace {
constexpr double kPi = 3.141592653589793238462643383279502884;
} // namespace

double StreamingResampler::besselI0(double x) {
    double sum = 1.0;
    double term = 1.0;
    const double half_x = 0.5 * x;
    for (int k = 1; k <= 30; ++k) {
        const double r = half_x / static_cast<double>(k);
        term *= r * r;
        sum += term;
        if (term < 1e-16 * sum) {
            break;
        }
    }
    return sum;
}

void StreamingResampler::prepare(double input_rate, double output_rate, int num_channels) {
    if (input_rate <= 0.0 || output_rate <= 0.0 || num_channels <= 0) {
        throw std::invalid_argument("Invalid resampler parameters");
    }

    in_rate_ = input_rate;
    out_rate_ = output_rate;
    num_channels_ = num_channels;
    step_ = in_rate_ / out_rate_;

    if (std::abs(in_rate_ - out_rate_) < 1e-6) {
        is_bypass_ = true;
        taps_ = 1;
        polyphase_.clear();
        history_.clear();
        phase_.assign(static_cast<size_t>(num_channels_), 0.0);
        return;
    }

    is_bypass_ = false;
    const double ratio = out_rate_ / in_rate_; // < 1 for downsampling, > 1 for upsampling
    const double cutoff = 0.91 * std::min(1.0, ratio);

    // Choose even number of taps so center is at (taps_ - 1) / 2.0 (symmetric interpolation).
    // Half-width in input samples: ~16 zero-crossings of the lowpass sinc.
    int half_taps = static_cast<int>(std::ceil(16.0 / std::min(1.0, ratio)));
    half_taps = std::clamp(half_taps, 12, 96);
    taps_ = 2 * half_taps;

    constexpr double kBeta = 7.85; // ~78 dB stopband attenuation
    const double inv_i0_beta = 1.0 / besselI0(kBeta);
    const double half_span = 0.5 * static_cast<double>(taps_);

    // Build (kNumPhases + 1) polyphase filters.
    // For fractional offset frac in [0, 1), output sample sits at time:
    //   t = (half_taps - 1) + frac  (relative to the start of the `taps_`-sample window)
    // Tap i reads sample at index i, so distance is d = i - ((half_taps - 1) + frac).
    polyphase_.resize(static_cast<size_t>(kNumPhases + 1) * static_cast<size_t>(taps_));

    for (int p = 0; p <= kNumPhases; ++p) {
        const double frac = static_cast<double>(p) / static_cast<double>(kNumPhases);
        const double center = static_cast<double>(half_taps - 1) + frac;
        double sum = 0.0;
        float* row = &polyphase_[static_cast<size_t>(p) * static_cast<size_t>(taps_)];

        for (int i = 0; i < taps_; ++i) {
            const double d = static_cast<double>(i) - center;
            const double u = d / half_span;
            double w = 0.0;
            if (std::abs(u) < 1.0) {
                w = besselI0(kBeta * std::sqrt(1.0 - u * u)) * inv_i0_beta;
            }
            const double x = cutoff * d;
            double s = 1.0;
            if (std::abs(x) > 1e-12) {
                s = std::sin(kPi * x) / (kPi * x);
            }
            const double coeff = cutoff * s * w;
            row[i] = static_cast<float>(coeff);
            sum += coeff;
        }

        if (std::abs(sum) > 1e-12) {
            const double inv_sum = 1.0 / sum;
            for (int i = 0; i < taps_; ++i) {
                row[i] = static_cast<float>(static_cast<double>(row[i]) * inv_sum);
            }
        }
    }

    history_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(taps_), 0.0f));
    phase_.assign(static_cast<size_t>(num_channels_), 0.0);
}

void StreamingResampler::reset() {
    for (auto& h : history_) {
        std::fill(h.begin(), h.end(), 0.0f);
    }
    std::fill(phase_.begin(), phase_.end(), 0.0);
}

int StreamingResampler::maxOutputFrames(int num_in) const {
    if (is_bypass_) {
        return num_in;
    }
    return static_cast<int>(std::ceil(static_cast<double>(num_in) / step_)) + 4;
}

int StreamingResampler::processChannel(int ch, const float* in, int num_in, float* out, int max_out) {
    if (num_in <= 0) {
        return 0;
    }
    if (is_bypass_) {
        const int n = std::min(num_in, max_out);
        if (in != out) {
            std::memcpy(out, in, static_cast<size_t>(n) * sizeof(float));
        }
        return n;
    }

    auto& hist = history_[static_cast<size_t>(ch)];
    double pos = phase_[static_cast<size_t>(ch)];
    int out_count = 0;

    // Virtual contiguous buffer of length (taps_ + num_in):
    //   index < taps_         -> hist[index]
    //   index >= taps_        -> in[index - taps_]
    // Output sample at virtual position `pos` uses window starting at `base = floor(pos)`
    // with taps `[base .. base + taps_ - 1]`. We can compute as long as `base + taps_ <= taps_ + num_in`,
    // i.e. `base <= num_in` -> wait: `base < num_in` guarantees `base + taps_ - 1 < taps_ + num_in - 1`,
    // actually `base <= num_in`? Let's be exact:
    // At the start of a block, hist holds the last `taps_` samples from previous blocks:
    //   indices [0 .. taps_-1] are old samples, indices [taps_ .. taps_+num_in-1] are new samples.
    // After consuming `num_in` samples, we shift left by `num_in` so the new hist holds
    //   the last `taps_` samples of the combined buffer, and `pos` decreases by `num_in`.
    // Therefore we compute all outputs with `floor(pos) < num_in` (so `base + taps_ <= taps_ + num_in - 1`
    // -> wait: max index accessed is `base + taps_ - 1`. If `base <= num_in`, max index is `num_in + taps_ - 1`
    // which IS the very last valid sample! Using `base < num_in` leaves `pos` in `[num_in, num_in + step_)`,
    // so after subtracting `num_in`, `pos` is always in `[0, step_)`!).
    // Wait: let's check continuity if `base == num_in`:
    // If `pos = num_in + 0.1`, after shifting left by `num_in`, in the NEXT block `pos = 0.1`
    // and `base = 0`, which reads `next_hist[0 .. taps_-1]`, which is IDENTICAL to
    // `cur_combined[num_in .. num_in + taps_ - 1]`!
    // So stopping strictly at `pos < static_cast<double>(num_in)` is 100% continuous and sample-exact!

    const int half_check = taps_;
    const double limit = static_cast<double>(num_in);

    while (pos < limit && out_count < max_out) {
        const int base = static_cast<int>(std::floor(pos));
        const double frac = pos - static_cast<double>(base);

        const double scaled = frac * static_cast<double>(kNumPhases);
        const int p0 = std::clamp(static_cast<int>(scaled), 0, kNumPhases - 1);
        const float alpha = static_cast<float>(scaled - static_cast<double>(p0));

        const float* row0 = &polyphase_[static_cast<size_t>(p0) * static_cast<size_t>(taps_)];
        const float* row1 = row0 + taps_;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        // Split dot product across hist[] and in[] without branching inside inner loop
        const int hist_count = std::max(0, std::min(half_check, taps_ - base));
        const float* h_ptr = hist.data() + base;
        for (int i = 0; i < hist_count; ++i) {
            const float s = h_ptr[i];
            acc0 += s * row0[i];
            acc1 += s * row1[i];
        }
        const int in_start = base + hist_count - taps_;
        const float* x_ptr = in + in_start;
        for (int i = hist_count; i < taps_; ++i) {
            const float s = x_ptr[i - hist_count];
            acc0 += s * row0[i];
            acc1 += s * row1[i];
        }

        out[out_count++] = acc0 + alpha * (acc1 - acc0);
        pos += step_;
    }

    // Shift history buffer by num_in samples
    if (num_in >= taps_) {
        std::memcpy(hist.data(), in + (num_in - taps_), static_cast<size_t>(taps_) * sizeof(float));
    } else {
        const int keep = taps_ - num_in;
        std::memmove(hist.data(), hist.data() + num_in, static_cast<size_t>(keep) * sizeof(float));
        std::memcpy(hist.data() + keep, in, static_cast<size_t>(num_in) * sizeof(float));
    }

    phase_[static_cast<size_t>(ch)] = pos - limit;
    return out_count;
}

int StreamingResampler::processPlanar(const float* const* in_ptrs, int num_in, float* const* out_ptrs, int max_out) {
    int out_frames = 0;
    for (int ch = 0; ch < num_channels_; ++ch) {
        out_frames = processChannel(ch, in_ptrs[ch], num_in, out_ptrs[ch], max_out);
    }
    return out_frames;
}

} // namespace fast_dpdfnet
