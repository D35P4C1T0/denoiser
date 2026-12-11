#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace fast_dpdfnet {

// Construct the exact Vorbis analysis/synthesis window used by DPDFNet / fast-dpdfnet:
//   w[n] = sin(0.5 * pi * sin^2(pi * (n + 0.5) / n_fft))
std::vector<float> makeVorbisWindow(int n_fft);

// Allocation-free-at-runtime mixed-radix Real FFT / IFFT matching numpy.fft.rfft / irfft.
// Supports any even length N whose half-length N/2 factors into 2, 3, 4, 5 (including 160, 320, 960)
// and falls back cleanly for any arbitrary remaining odd factor.
class RealFFT {
public:
    RealFFT() = default;
    explicit RealFFT(int n_fft);

    void prepare(int n_fft);

    int size() const { return n_; }
    int numBins() const { return n_ / 2 + 1; }

    // Forward real-to-complex FFT (unnormalized, matches numpy.fft.rfft).
    // input: n_ floats
    // output_interleaved: 2 * (n_/2 + 1) floats [re0, im0, re1, im1, ...]
    void forward(const float* input, float* output_interleaved);

    // Inverse complex-to-real FFT (normalized by 1/N, matches numpy.fft.irfft).
    // input_interleaved: 2 * (n_/2 + 1) floats [re0, im0, ...]
    // output: n_ floats
    void inverse(const float* input_interleaved, float* output);

private:
    struct Stage {
        int radix = 0;
        int m = 0;       // sub-DFT stride
        int q = 0;       // number of sub-DFTs
        std::vector<std::complex<double>> twiddles; // length (radix - 1) * m
    };

    void complexFFT(std::vector<std::complex<double>>& data, bool inverse);

    int n_ = 0;
    int half_ = 0;
    std::vector<Stage> stages_;
    std::vector<std::complex<double>> real_twiddles_; // exp(-i * 2*pi*k / N) for k=0..half-1
    std::vector<std::complex<double>> buf_a_;
    std::vector<std::complex<double>> buf_b_;
};

} // namespace fast_dpdfnet
