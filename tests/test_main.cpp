#include "cli/wav_io.h"
#include "dsp/fft.h"
#include "dsp/resampler.h"
#include "engine/base64.h"
#include "engine/dpdfnet_engine.h"
#include "engine/model_discovery.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

int g_failures = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "[FAIL] " << __func__ << ": " << (msg) << "\n";           \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

void testVorbisWindow() {
    for (int n_fft : {160, 320, 960}) {
        auto w = fast_dpdfnet::makeVorbisWindow(n_fft);
        CHECK(static_cast<int>(w.size()) == n_fft, "window size mismatch");

        // Vorbis window satisfies exact Princen-Bradley COLA condition: w[i]^2 + w[i + N/2]^2 == 1
        double max_err = 0.0;
        const int half = n_fft / 2;
        for (int i = 0; i < half; ++i) {
            const double sum = static_cast<double>(w[i]) * w[i] + static_cast<double>(w[i + half]) * w[i + half];
            max_err = std::max(max_err, std::abs(sum - 1.0));
        }
        CHECK(max_err < 1e-6, "Vorbis window COLA error too large");
    }
    std::cout << "[PASS] testVorbisWindow\n";
}

void testRealFFT() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int n_fft : {160, 320, 960}) {
        fast_dpdfnet::RealFFT fft(n_fft);
        std::vector<float> x(static_cast<size_t>(n_fft));
        for (float& v : x) v = dist(rng);

        std::vector<float> spec(static_cast<size_t>(fft.numBins()) * 2);
        fft.forward(x.data(), spec.data());

        // Compare against naive O(N^2) DFT
        double max_spec_err = 0.0;
        for (int k = 0; k < fft.numBins(); ++k) {
            double re = 0.0, im = 0.0;
            for (int n = 0; n < n_fft; ++n) {
                const double ang = -2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(n_fft);
                re += static_cast<double>(x[static_cast<size_t>(n)]) * std::cos(ang);
                im += static_cast<double>(x[static_cast<size_t>(n)]) * std::sin(ang);
            }
            max_spec_err = std::max(max_spec_err, std::abs(re - spec[static_cast<size_t>(2 * k)]));
            max_spec_err = std::max(max_spec_err, std::abs(im - spec[static_cast<size_t>(2 * k + 1)]));
        }
        CHECK(max_spec_err < 1e-4, "FFT forward error vs exact DFT too high for N=" + std::to_string(n_fft));

        // Round-trip inverse FFT
        std::vector<float> recon(static_cast<size_t>(n_fft));
        fft.inverse(spec.data(), recon.data());
        double max_rt_err = 0.0;
        for (int n = 0; n < n_fft; ++n) {
            max_rt_err = std::max(max_rt_err, std::abs(static_cast<double>(x[static_cast<size_t>(n)] - recon[static_cast<size_t>(n)])));
        }
        CHECK(max_rt_err < 1e-5, "FFT round-trip error too high for N=" + std::to_string(n_fft));
    }
    std::cout << "[PASS] testRealFFT (N=160, 320, 960)\n";
}

void testBase64() {
    auto dec = fast_dpdfnet::decodeBase64("SGVsbG8sIFZTVDMh");
    std::string s(dec.begin(), dec.end());
    CHECK(s == "Hello, VST3!", "Base64 decode mismatch: " + s);
    std::cout << "[PASS] testBase64\n";
}

void testStreamingResampler() {
    const std::vector<double> host_rates = {8000.0, 16000.0, 32000.0, 44100.0, 48000.0, 96000.0};
    const double model_rate = 16000.0;

    for (double sr : host_rates) {
        fast_dpdfnet::StreamingResampler down, up;
        down.prepare(sr, model_rate, 1);
        up.prepare(model_rate, sr, 1);

        // 0.5 second 1 kHz sine wave (well inside both 8kHz & 16kHz passbands)
        const int n_total = static_cast<int>(sr * 0.5);
        std::vector<float> src(static_cast<size_t>(n_total));
        for (int i = 0; i < n_total; ++i) {
            src[static_cast<size_t>(i)] = static_cast<float>(0.8 * std::sin(2.0 * kPi * 1000.0 * i / sr));
        }

        // Process in irregular DAW-like blocks (137 samples)
        std::vector<float> out;
        out.reserve(static_cast<size_t>(n_total + 128));
        std::vector<float> mid(static_cast<size_t>(down.maxOutputFrames(256)));
        std::vector<float> back(static_cast<size_t>(up.maxOutputFrames(static_cast<int>(mid.size()))));

        int pos = 0;
        while (pos < n_total) {
            const int blk = std::min(137, n_total - pos);
            const int m = down.processChannel(0, src.data() + pos, blk, mid.data(), static_cast<int>(mid.size()));
            const int u = up.processChannel(0, mid.data(), m, back.data(), static_cast<int>(back.size()));
            out.insert(out.end(), back.begin(), back.begin() + u);
            pos += blk;
        }

        const double exact_delay = down.latencyInputSamples() + up.latencyOutputSamples();
        // Compare steady-state region against exact continuous-time delayed sine wave
        const int margin = std::max(256, static_cast<int>(std::ceil(exact_delay)) + 128);
        double err_sq = 0.0;
        double ref_sq = 0.0;
        for (int i = margin; i < static_cast<int>(out.size()) - margin; ++i) {
            const double t_src = static_cast<double>(i) - exact_delay;
            const double r = 0.8 * std::sin(2.0 * kPi * 1000.0 * t_src / sr);
            const double y = out[static_cast<size_t>(i)];
            err_sq += (y - r) * (y - r);
            ref_sq += r * r;
        }
        const double snr_db = 10.0 * std::log10(ref_sq / (err_sq + 1e-15));
        CHECK(snr_db > 65.0, "Resampler roundtrip SNR too low at sr=" + std::to_string(sr) + " (" + std::to_string(snr_db) + " dB)");
    }
    std::cout << "[PASS] testStreamingResampler (8k/16k/32k/44.1k/48k/96k)\n";
}

void testModelPipeline(const std::string& model_path) {
    std::cout << "[INFO] Testing ONNX model pipeline with: " << model_path << "\n";

    // Test at 16 kHz (mono) and 48 kHz (stereo) with irregular block sizes
    for (double host_sr : {16000.0, 48000.0, 44100.0}) {
        const int num_ch = (host_sr == 16000.0) ? 1 : 2;
        fast_dpdfnet::DenoiserPipeline pipe;
        std::string err;
        CHECK(pipe.loadModel(model_path, 1, &err), "loadModel failed: " + err);
        if (!pipe.isLoaded()) return;

        pipe.prepare(host_sr, num_ch, 512, 4);
        const int latency = pipe.latencySamples();
        CHECK(latency > 0, "Expected positive latency when model is loaded");

        // Synthetic signal: 1.0s of pure stationary white noise followed by 1.0s of harmonic speech-like tone + noise
        const int n_sec = static_cast<int>(host_sr);
        const int n_total = 2 * n_sec + latency;
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.06f);

        std::vector<std::vector<float>> in_buf(static_cast<size_t>(num_ch), std::vector<float>(static_cast<size_t>(n_total), 0.0f));
        std::vector<std::vector<float>> out_buf(static_cast<size_t>(num_ch), std::vector<float>(static_cast<size_t>(n_total), 0.0f));

        for (int i = 0; i < 2 * n_sec; ++i) {
            const float noise = nd(rng);
            float voice = 0.0f;
            if (i >= n_sec) {
                const double t = static_cast<double>(i - n_sec) / host_sr;
                const double f0 = 150.0 + 20.0 * std::sin(2.0 * kPi * 1.5 * t);
                for (int k = 1; k <= 6; ++k) {
                    voice += static_cast<float>((0.18 / k) * std::sin(2.0 * kPi * k * f0 * t));
                }
            }
            for (int c = 0; c < num_ch; ++c) {
                in_buf[static_cast<size_t>(c)][static_cast<size_t>(i)] =
                    (c == 0 ? 1.0f : 0.7f) * (voice + noise);
            }
        }

        // Process using varying block sizes (64, 128, 256, 512, 137)
        const int block_sizes[] = {64, 137, 256, 512, 128};
        int blk_idx = 0;
        int pos = 0;
        while (pos < n_total) {
            const int blk = std::min(block_sizes[blk_idx++ % 5], n_total - pos);
            const float* in_p[2] = {};
            float* out_p[2] = {};
            for (int c = 0; c < num_ch; ++c) {
                in_p[c] = in_buf[static_cast<size_t>(c)].data() + pos;
                out_p[c] = out_buf[static_cast<size_t>(c)].data() + pos;
            }
            pipe.process(in_p, out_p, blk, 1.0f, 1.0f, 1.0f, false);
            pos += blk;
        }

        // Verify noise floor in noise-only region (0.3s..0.9s) is strongly attenuated!
        const int start_n = static_cast<int>(0.3 * host_sr);
        const int end_n = static_cast<int>(0.9 * host_sr);
        double in_noise_pwr = 0.0, out_noise_pwr = 0.0;
        for (int i = start_n; i < end_n; ++i) {
            const double x = in_buf[0][static_cast<size_t>(i)];
            const double y = out_buf[0][static_cast<size_t>(i + latency)];
            CHECK(std::isfinite(y), "Non-finite sample emitted by DenoiserPipeline");
            in_noise_pwr += x * x;
            out_noise_pwr += y * y;
        }
        const double atten_db = 10.0 * std::log10((in_noise_pwr + 1e-12) / (out_noise_pwr + 1e-12));

        // Verify harmonic speech energy in 1.2s..1.8s is preserved!
        const int start_s = static_cast<int>(1.2 * host_sr);
        const int end_s = static_cast<int>(1.8 * host_sr);
        double out_speech_pwr = 0.0;
        for (int i = start_s; i < end_s; ++i) {
            const double y = out_buf[0][static_cast<size_t>(i + latency)];
            out_speech_pwr += y * y;
        }
        const double speech_rms = std::sqrt(out_speech_pwr / static_cast<double>(end_s - start_s));

        std::cout << "  sr=" << host_sr << "Hz ch=" << num_ch
                  << " | latency=" << latency << " samp"
                  << " | noise attenuation=" << atten_db << " dB"
                  << " | speech RMS=" << speech_rms << "\n";

        CHECK(atten_db > 10.0, "Expected >10 dB noise attenuation at sr=" + std::to_string(host_sr));
        CHECK(speech_rms > 0.05, "Expected speech signal preserved at sr=" + std::to_string(host_sr));

        // Verify bypass outputs exact latency-aligned dry audio
        pipe.reset();
        std::vector<float> byp_out(static_cast<size_t>(n_total), 0.0f);
        std::vector<float> byp_out_r(static_cast<size_t>(n_total), 0.0f);
        pos = 0;
        while (pos < n_total) {
            const int blk = std::min(256, n_total - pos);
            const float* in_p[2] = { in_buf[0].data() + pos, num_ch > 1 ? in_buf[1].data() + pos : nullptr };
            float* out_p[2] = { byp_out.data() + pos, num_ch > 1 ? byp_out_r.data() + pos : nullptr };
            pipe.process(in_p, out_p, blk, 1.0f, 1.0f, 1.0f, true);
            pos += blk;
        }
        double max_byp_err = 0.0;
        for (int i = 0; i < n_sec; ++i) {
            max_byp_err = std::max(max_byp_err, std::abs(static_cast<double>(in_buf[0][static_cast<size_t>(i)] - byp_out[static_cast<size_t>(i + latency)])));
        }
        CHECK(max_byp_err < 1e-6, "Bypass dry delay alignment error too large");

        // Verify vocal-friendly Max Reduction (12 dB) caps noise attenuation around ~10-15 dB instead of 70+ dB!
        pipe.reset();
        std::vector<std::vector<float>> gentle_out(static_cast<size_t>(num_ch), std::vector<float>(static_cast<size_t>(n_total), 0.0f));
        fast_dpdfnet::DenoiseParams gentle_params;
        gentle_params.max_reduction_db = 12.0f;
        gentle_params.smoothness = 0.35f;
        gentle_params.air_preserve = 0.0f;
        gentle_params.dereverb = 0.0f;
        pos = 0;
        while (pos < n_total) {
            const int blk = std::min(256, n_total - pos);
            const float* in_p[2] = {};
            float* out_p[2] = {};
            for (int c = 0; c < num_ch; ++c) {
                in_p[c] = in_buf[static_cast<size_t>(c)].data() + pos;
                out_p[c] = gentle_out[static_cast<size_t>(c)].data() + pos;
            }
            pipe.process(in_p, out_p, blk, gentle_params);
            pos += blk;
        }
        double gentle_noise_pwr = 0.0;
        for (int i = start_n; i < end_n; ++i) {
            const double y = gentle_out[0][static_cast<size_t>(i + latency)];
            gentle_noise_pwr += y * y;
        }
        const double gentle_atten_db = 10.0 * std::log10((in_noise_pwr + 1e-12) / (gentle_noise_pwr + 1e-12));
        std::cout << "  sr=" << host_sr << "Hz gentle (max_red=12dB) noise attenuation=" << gentle_atten_db << " dB\n";
        // Account for 16kHz model band-limiting when host_sr > 16kHz (adds ~4.8 dB wideband white noise attenuation)
        const double upper_bound = (host_sr > 20000.0 && pipe.modelInfo().sample_rate <= 16000) ? 20.0 : 15.0;
        CHECK(gentle_atten_db > 8.0 && gentle_atten_db < upper_bound,
              "Expected capped attenuation for 12 dB Max Reduction, got " + std::to_string(gentle_atten_db) + " dB");

        if (num_ch != 1) continue;
        const int decay_start = n_sec * 3 / 2;
        for (int idx = decay_start; idx < 2 * n_sec; ++idx) {
            const float elapsed = static_cast<float>(idx - decay_start) / n_sec;
            in_buf[0][idx] = in_buf[0][idx] * std::exp(-16.0f * elapsed) + 0.25f * nd(rng);
        }
        auto render = [&](const fast_dpdfnet::DenoiseParams& params) {
            pipe.reset();
            std::vector<float> output(n_total);
            for (int idx = 0; idx < n_total; idx += 137) {
                const float* input = in_buf[0].data() + idx;
                float* destination = output.data() + idx;
                pipe.process(&input, &destination, std::min(137, n_total - idx), params);
            }
            return output;
        };
        auto energy = [latency](const std::vector<float>& audio, int begin, int end) {
            double power = 0.0;
            for (int idx = begin; idx < end; ++idx) {
                const double sample = audio[idx + latency];
                power += sample * sample;
            }
            return power;
        };
        fast_dpdfnet::DenoiseParams defaults;
        const auto tuned = render(defaults);
        defaults.dereverb = 0.0f;
        const auto reference = render(defaults);
        CHECK(energy(tuned, start_n, end_n) < 0.004 * in_noise_pwr, "Expected >24 dB default noise reduction");
        CHECK(energy(tuned, start_s, decay_start) > 0.95 * energy(reference, start_s, decay_start),
              "De-reverb attenuated sustained voice");
        const int tail_start = decay_start + n_sec / 10;
        const int tail_end = decay_start + n_sec / 4;
        CHECK(energy(tuned, tail_start, tail_end) < 0.98 * energy(reference, tail_start, tail_end),
              "Expected lower energy in the decaying tail");
    }

    std::cout << "[PASS] testModelPipeline\n";
}

} // namespace

int main(int argc, char** argv) {
    testVorbisWindow();
    testRealFFT();
    testBase64();
    testStreamingResampler();

    std::string model_path;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        }
    }
    if (model_path.empty()) {
        if (const char* env_m = std::getenv("FAST_DPDFNET_TEST_MODEL")) {
            model_path = env_m;
        }
    }
    if (model_path.empty()) {
        auto discovered = fast_dpdfnet::discoverAvailableModels();
        if (!discovered.empty()) {
            model_path = discovered[0].path.string();
        }
    }

    if (!model_path.empty()) {
        testModelPipeline(model_path);
    } else {
        std::cout << "[SKIP] testModelPipeline (no .onnx model found; pass --model <path.onnx>)\n";
    }

    if (g_failures > 0) {
        std::cerr << "\nTotal failures: " << g_failures << "\n";
        return 1;
    }
    std::cout << "\nAll tests passed!\n";
    return 0;
}
