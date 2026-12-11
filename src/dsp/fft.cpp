#include "dsp/fft.h"

#include <cmath>
#include <stdexcept>

namespace fast_dpdfnet {

namespace {
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;
} // namespace

std::vector<float> makeVorbisWindow(int n_fft) {
    std::vector<float> win(static_cast<size_t>(n_fft));
    const double inv_n = 1.0 / static_cast<double>(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        const double s = std::sin(kPi * (static_cast<double>(i) + 0.5) * inv_n);
        win[static_cast<size_t>(i)] = static_cast<float>(std::sin(0.5 * kPi * s * s));
    }
    return win;
}

RealFFT::RealFFT(int n_fft) {
    prepare(n_fft);
}

void RealFFT::prepare(int n_fft) {
    if (n_fft <= 0 || (n_fft % 2) != 0) {
        throw std::invalid_argument("RealFFT requires a positive even FFT length");
    }
    n_ = n_fft;
    half_ = n_fft / 2;

    // Factorize half_ into radices (prefer 4, 2, 5, 3, then any remaining prime factor)
    stages_.clear();
    int rem = half_;
    int m = 1;
    auto push_stage = [&](int radix) {
        Stage st;
        st.radix = radix;
        st.m = m;
        st.q = rem / radix;
        st.twiddles.resize(static_cast<size_t>((radix - 1) * m));
        for (int r = 1; r < radix; ++r) {
            for (int k = 0; k < m; ++k) {
                const double angle = -kTwoPi * static_cast<double>(r * k) / static_cast<double>(radix * m);
                st.twiddles[static_cast<size_t>((r - 1) * m + k)] = std::complex<double>(std::cos(angle), std::sin(angle));
            }
        }
        stages_.push_back(std::move(st));
        m *= radix;
        rem /= radix;
    };

    while (rem % 4 == 0) push_stage(4);
    while (rem % 2 == 0) push_stage(2);
    while (rem % 5 == 0) push_stage(5);
    while (rem % 3 == 0) push_stage(3);
    int factor = 7;
    while (rem > 1) {
        while (rem % factor == 0) {
            push_stage(factor);
        }
        factor += 2;
        if (factor * factor > rem && rem > 1) {
            push_stage(rem);
            break;
        }
    }

    real_twiddles_.resize(static_cast<size_t>(half_));
    for (int k = 0; k < half_; ++k) {
        const double angle = -kTwoPi * static_cast<double>(k) / static_cast<double>(n_);
        real_twiddles_[static_cast<size_t>(k)] = std::complex<double>(std::cos(angle), std::sin(angle));
    }

    buf_a_.resize(static_cast<size_t>(half_));
    buf_b_.resize(static_cast<size_t>(half_));
}

void RealFFT::complexFFT(std::vector<std::complex<double>>& data, bool inverse) {
    // Stockham auto-sort mixed-radix FFT.
    // For inverse transform, conjugate input, run forward FFT, conjugate & scale output.
    if (inverse) {
        for (auto& v : data) {
            v = std::conj(v);
        }
    }

    std::complex<double>* src = data.data();
    std::complex<double>* dst = buf_b_.data();

    constexpr double kSin60 = 0.86602540378443864676372317075294;
    constexpr double kCos72 = 0.30901699437494742410229341718282;
    constexpr double kSin72 = 0.95105651629515357211643933337938;
    constexpr double kCos144 = -0.80901699437494742410229341718282;
    constexpr double kSin144 = 0.58778525229247312916870595463907;

    for (const Stage& st : stages_) {
        const int R = st.radix;
        const int M = st.m;
        const int Q = st.q;
        const int RM = R * M;

        if (R == 2) {
            for (int q = 0; q < Q; ++q) {
                for (int k = 0; k < M; ++k) {
                    const auto a0 = src[q * M + k];
                    const auto a1 = src[(q + Q) * M + k] * st.twiddles[k];
                    dst[q * RM + k] = a0 + a1;
                    dst[q * RM + M + k] = a0 - a1;
                }
            }
        } else if (R == 4) {
            for (int q = 0; q < Q; ++q) {
                for (int k = 0; k < M; ++k) {
                    const auto a0 = src[q * M + k];
                    const auto a1 = src[(q + Q) * M + k] * st.twiddles[k];
                    const auto a2 = src[(q + 2 * Q) * M + k] * st.twiddles[M + k];
                    const auto a3 = src[(q + 3 * Q) * M + k] * st.twiddles[2 * M + k];

                    const auto t0 = a0 + a2;
                    const auto t1 = a0 - a2;
                    const auto t2 = a1 + a3;
                    const auto t3 = a1 - a3;
                    // -i * t3 = (t3.imag(), -t3.real())
                    const std::complex<double> mt3i(t3.imag(), -t3.real());

                    dst[q * RM + k] = t0 + t2;
                    dst[q * RM + M + k] = t1 + mt3i;
                    dst[q * RM + 2 * M + k] = t0 - t2;
                    dst[q * RM + 3 * M + k] = t1 - mt3i;
                }
            }
        } else if (R == 3) {
            for (int q = 0; q < Q; ++q) {
                for (int k = 0; k < M; ++k) {
                    const auto a0 = src[q * M + k];
                    const auto a1 = src[(q + Q) * M + k] * st.twiddles[k];
                    const auto a2 = src[(q + 2 * Q) * M + k] * st.twiddles[M + k];

                    const auto s12 = a1 + a2;
                    const auto d12 = a1 - a2;
                    const auto m1 = a0 - 0.5 * s12;
                    // -i * sin(60) * d12
                    const std::complex<double> m2(kSin60 * d12.imag(), -kSin60 * d12.real());

                    dst[q * RM + k] = a0 + s12;
                    dst[q * RM + M + k] = m1 + m2;
                    dst[q * RM + 2 * M + k] = m1 - m2;
                }
            }
        } else if (R == 5) {
            for (int q = 0; q < Q; ++q) {
                for (int k = 0; k < M; ++k) {
                    const auto a0 = src[q * M + k];
                    const auto a1 = src[(q + Q) * M + k] * st.twiddles[k];
                    const auto a2 = src[(q + 2 * Q) * M + k] * st.twiddles[M + k];
                    const auto a3 = src[(q + 3 * Q) * M + k] * st.twiddles[2 * M + k];
                    const auto a4 = src[(q + 4 * Q) * M + k] * st.twiddles[3 * M + k];

                    const auto t1 = a1 + a4;
                    const auto t2 = a2 + a3;
                    const auto t3 = a1 - a4;
                    const auto t4 = a2 - a3;

                    const auto m1 = a0 + kCos72 * t1 + kCos144 * t2;
                    const auto m2 = a0 + kCos144 * t1 + kCos72 * t2;

                    const auto s1 = kSin72 * t3 + kSin144 * t4;
                    const auto s2 = kSin144 * t3 - kSin72 * t4;
                    const std::complex<double> is1(s1.imag(), -s1.real());
                    const std::complex<double> is2(s2.imag(), -s2.real());

                    dst[q * RM + k] = a0 + t1 + t2;
                    dst[q * RM + M + k] = m1 + is1;
                    dst[q * RM + 2 * M + k] = m2 + is2;
                    dst[q * RM + 3 * M + k] = m2 - is2;
                    dst[q * RM + 4 * M + k] = m1 - is1;
                }
            }
        } else {
            // General radix DFT fallback
            for (int q = 0; q < Q; ++q) {
                for (int k = 0; k < M; ++k) {
                    for (int r_out = 0; r_out < R; ++r_out) {
                        std::complex<double> sum(0.0, 0.0);
                        for (int r_in = 0; r_in < R; ++r_in) {
                            auto val = src[(q + r_in * Q) * M + k];
                            if (r_in > 0) {
                                val *= st.twiddles[static_cast<size_t>((r_in - 1) * M + k)];
                            }
                            const double ang = -kTwoPi * static_cast<double>(r_in * r_out) / static_cast<double>(R);
                            sum += val * std::complex<double>(std::cos(ang), std::sin(ang));
                        }
                        dst[q * RM + r_out * M + k] = sum;
                    }
                }
            }
        }

        std::swap(src, dst);
    }

    if (src != data.data()) {
        std::copy(src, src + half_, data.data());
    }

    if (inverse) {
        const double inv_m = 1.0 / static_cast<double>(half_);
        for (auto& v : data) {
            v = std::conj(v) * inv_m;
        }
    }
}

void RealFFT::forward(const float* input, float* output_interleaved) {
    for (int k = 0; k < half_; ++k) {
        buf_a_[static_cast<size_t>(k)] = std::complex<double>(
            static_cast<double>(input[2 * k]),
            static_cast<double>(input[2 * k + 1])
        );
    }

    complexFFT(buf_a_, false);

    // DC and Nyquist bins
    const auto z0 = buf_a_[0];
    output_interleaved[0] = static_cast<float>(z0.real() + z0.imag());
    output_interleaved[1] = 0.0f;
    output_interleaved[2 * half_] = static_cast<float>(z0.real() - z0.imag());
    output_interleaved[2 * half_ + 1] = 0.0f;

    // Bins 1 .. half_-1
    for (int k = 1; k < half_; ++k) {
        const auto zk = buf_a_[static_cast<size_t>(k)];
        const auto zmk_conj = std::conj(buf_a_[static_cast<size_t>(half_ - k)]);
        const auto even = 0.5 * (zk + zmk_conj);
        const auto diff = zk - zmk_conj;
        // odd = -0.5i * (zk - conj(z[M-k])) = (0.5 * diff.imag(), -0.5 * diff.real())
        const std::complex<double> odd(0.5 * diff.imag(), -0.5 * diff.real());
        const auto xk = even + real_twiddles_[static_cast<size_t>(k)] * odd;
        output_interleaved[2 * k] = static_cast<float>(xk.real());
        output_interleaved[2 * k + 1] = static_cast<float>(xk.imag());
    }
}

void RealFFT::inverse(const float* input_interleaved, float* output) {
    const double x0 = static_cast<double>(input_interleaved[0]);
    const double x_nyq = static_cast<double>(input_interleaved[2 * half_]);
    buf_a_[0] = std::complex<double>(0.5 * (x0 + x_nyq), 0.5 * (x0 - x_nyq));

    for (int k = 1; k < half_; ++k) {
        const std::complex<double> xk(
            static_cast<double>(input_interleaved[2 * k]),
            static_cast<double>(input_interleaved[2 * k + 1])
        );
        const std::complex<double> xmk_conj(
            static_cast<double>(input_interleaved[2 * (half_ - k)]),
            -static_cast<double>(input_interleaved[2 * (half_ - k) + 1])
        );
        const auto even = 0.5 * (xk + xmk_conj);
        // W_N^{-k} = conj(W_N^{k})
        const auto odd = 0.5 * (xk - xmk_conj) * std::conj(real_twiddles_[static_cast<size_t>(k)]);
        // z[k] = even + i * odd
        buf_a_[static_cast<size_t>(k)] = even + std::complex<double>(-odd.imag(), odd.real());
    }

    complexFFT(buf_a_, true);

    for (int k = 0; k < half_; ++k) {
        output[2 * k] = static_cast<float>(buf_a_[static_cast<size_t>(k)].real());
        output[2 * k + 1] = static_cast<float>(buf_a_[static_cast<size_t>(k)].imag());
    }
}

} // namespace fast_dpdfnet
