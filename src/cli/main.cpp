#include "cli/wav_io.h"
#include "engine/dpdfnet_engine.h"
#include "engine/model_discovery.h"

#include <chrono>
#include <iostream>
#include <string>
#include <vector>

namespace {

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " --model <path.onnx> --in <noisy.wav> --out <clean.wav> [options]\n"
              << "Options:\n"
              << "  --chunk-frames <T>  Chunk frames for Seq-BT models (1, 2, 4, 10; default 4)\n"
              << "  --block-size <N>    Simulated DAW host block size in samples (default 256)\n"
              << "  --mix <0..1>        Wet/dry mix (default 1.0)\n"
              << "  --max-reduction <dB> Max per-bin reduction in dB, 0..60 (default 30)\n"
              << "  --smoothness <0..1> Temporal gain smoothing (default 0.35)\n"
              << "  --air <0..1>        >7 kHz air preserve for 16 kHz models (default 0.70)\n"
              << "  --dereverb <0..1>   Late room tail suppression (default 0.60)\n"
              << "  --threads <N>       ONNX Runtime intra-op threads (default 1)\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string in_path;
    std::string out_path;
    int chunk_frames = 4;
    int block_size = 256;
    fast_dpdfnet::DenoiseParams params;
    int threads = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--chunk-frames" && i + 1 < argc) chunk_frames = std::stoi(argv[++i]);
        else if (arg == "--block-size" && i + 1 < argc) block_size = std::stoi(argv[++i]);
        else if (arg == "--mix" && i + 1 < argc) params.wet_mix = std::stof(argv[++i]);
        else if (arg == "--max-reduction" && i + 1 < argc) params.max_reduction_db = std::stof(argv[++i]);
        else if (arg == "--smoothness" && i + 1 < argc) params.smoothness = std::stof(argv[++i]);
        else if (arg == "--air" && i + 1 < argc) params.air_preserve = std::stof(argv[++i]);
        else if (arg == "--dereverb" && i + 1 < argc) params.dereverb = std::stof(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    if (model_path.empty()) {
        auto models = fast_dpdfnet::discoverAvailableModels();
        if (!models.empty()) {
            model_path = models[0].path.string();
        }
    }

    if (model_path.empty() || in_path.empty() || out_path.empty()) {
        printUsage(argv[0]);
        return 1;
    }

    try {
        auto wav = fast_dpdfnet::readWavFile(in_path);
        const int num_ch = std::min(wav.num_channels, 2);
        const size_t num_frames = wav.channels[0].size();

        fast_dpdfnet::DenoiserPipeline pipeline;
        std::string err;
        if (!pipeline.loadModel(model_path, threads, &err)) {
            std::cerr << "Failed to load model: " << err << "\n";
            return 2;
        }

        pipeline.prepare(static_cast<double>(wav.sample_rate), num_ch, block_size, chunk_frames);
        const int latency = pipeline.latencySamples();
        const auto& info = pipeline.modelInfo();

        std::cout << "Loaded model: " << model_path
                  << " | format=" << (info.format == fast_dpdfnet::ModelFormat::SeqBT ? "seq_bt_v1" : "t1")
                  << " | model_sr=" << info.sample_rate << " Hz"
                  << " | host_sr=" << wav.sample_rate << " Hz"
                  << " | ch=" << num_ch
                  << " | chunk=" << pipeline.effectiveChunkFrames() * 10 << " ms"
                  << " | latency=" << latency << " samples ("
                  << (1000.0 * latency / wav.sample_rate) << " ms)\n";

        // Pad input with `latency` trailing zeros so we can strip leading latency cleanly
        const size_t total_len = num_frames + static_cast<size_t>(latency);
        std::vector<std::vector<float>> padded_in(static_cast<size_t>(num_ch), std::vector<float>(total_len, 0.0f));
        std::vector<std::vector<float>> padded_out(static_cast<size_t>(num_ch), std::vector<float>(total_len, 0.0f));
        for (int c = 0; c < num_ch; ++c) {
            std::copy(wav.channels[static_cast<size_t>(c)].begin(),
                      wav.channels[static_cast<size_t>(c)].end(),
                      padded_in[static_cast<size_t>(c)].begin());
        }

        const auto t0 = std::chrono::steady_clock::now();
        size_t pos = 0;
        while (pos < total_len) {
            const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(block_size), total_len - pos));
            const float* in_ptrs[2] = {};
            float* out_ptrs[2] = {};
            for (int c = 0; c < num_ch; ++c) {
                in_ptrs[c] = padded_in[static_cast<size_t>(c)].data() + pos;
                out_ptrs[c] = padded_out[static_cast<size_t>(c)].data() + pos;
            }
            pipeline.process(in_ptrs, out_ptrs, n, params);
            pos += static_cast<size_t>(n);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double audio_s = static_cast<double>(num_frames) / static_cast<double>(wav.sample_rate);
        const double rtf = (elapsed_ms / 1000.0) / audio_s;

        fast_dpdfnet::WavAudio out_wav;
        out_wav.sample_rate = wav.sample_rate;
        out_wav.num_channels = num_ch;
        out_wav.channels.assign(static_cast<size_t>(num_ch), std::vector<float>(num_frames));
        for (int c = 0; c < num_ch; ++c) {
            std::copy(
                padded_out[static_cast<size_t>(c)].begin() + latency,
                padded_out[static_cast<size_t>(c)].begin() + latency + static_cast<ptrdiff_t>(num_frames),
                out_wav.channels[static_cast<size_t>(c)].begin());
        }

        fast_dpdfnet::writeWavFile16(out_path, out_wav);
        std::cout << "Wrote " << out_path << " | audio=" << audio_s << "s | wall=" << elapsed_ms
                  << "ms | RTF=" << rtf << " (" << (1.0 / rtf) << "x real-time)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 3;
    }
}
