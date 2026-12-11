#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fast_dpdfnet {

struct WavAudio {
    int sample_rate = 16000;
    int num_channels = 1;
    std::vector<std::vector<float>> channels; // [ch][sample]
};

inline WavAudio readWavFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Cannot open WAV file for reading: " + path);
    }

    auto readU32 = [&]() -> uint32_t {
        uint8_t b[4]{};
        f.read(reinterpret_cast<char*>(b), 4);
        return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
               (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    };
    auto readU16 = [&]() -> uint16_t {
        uint8_t b[2]{};
        f.read(reinterpret_cast<char*>(b), 2);
        return static_cast<uint16_t>(b[0] | (b[1] << 8));
    };

    char riff[4]{};
    f.read(riff, 4);
    (void)readU32();
    char wave[4]{};
    f.read(wave, 4);
    if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(wave, "WAVE", 4) != 0) {
        throw std::runtime_error("Not a RIFF/WAVE file: " + path);
    }

    uint16_t audio_fmt = 0;
    uint16_t num_ch = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    std::vector<uint8_t> data_bytes;

    while (f && !f.eof()) {
        char id[4]{};
        f.read(id, 4);
        if (f.gcount() < 4) break;
        const uint32_t sz = readU32();
        if (std::memcmp(id, "fmt ", 4) == 0) {
            audio_fmt = readU16();
            num_ch = readU16();
            sample_rate = readU32();
            (void)readU32(); // byte_rate
            (void)readU16(); // block_align
            bits_per_sample = readU16();
            if (sz > 16) {
                f.seekg(static_cast<std::streamoff>(sz - 16), std::ios::cur);
            }
        } else if (std::memcmp(id, "data", 4) == 0) {
            data_bytes.resize(sz);
            f.read(reinterpret_cast<char*>(data_bytes.data()), static_cast<std::streamsize>(sz));
        } else {
            f.seekg(static_cast<std::streamoff>(sz + (sz & 1u)), std::ios::cur);
        }
    }

    if (num_ch == 0 || sample_rate == 0 || data_bytes.empty()) {
        throw std::runtime_error("Malformed or empty WAV file: " + path);
    }

    WavAudio out;
    out.sample_rate = static_cast<int>(sample_rate);
    out.num_channels = static_cast<int>(num_ch);

    if (audio_fmt == 1 && bits_per_sample == 16) {
        const size_t num_frames = data_bytes.size() / (static_cast<size_t>(num_ch) * 2);
        out.channels.assign(num_ch, std::vector<float>(num_frames));
        const int16_t* src = reinterpret_cast<const int16_t*>(data_bytes.data());
        for (size_t i = 0; i < num_frames; ++i) {
            for (int c = 0; c < out.num_channels; ++c) {
                out.channels[static_cast<size_t>(c)][i] =
                    static_cast<float>(src[i * static_cast<size_t>(num_ch) + static_cast<size_t>(c)]) / 32768.0f;
            }
        }
    } else if (audio_fmt == 3 && bits_per_sample == 32) {
        const size_t num_frames = data_bytes.size() / (static_cast<size_t>(num_ch) * 4);
        out.channels.assign(num_ch, std::vector<float>(num_frames));
        const float* src = reinterpret_cast<const float*>(data_bytes.data());
        for (size_t i = 0; i < num_frames; ++i) {
            for (int c = 0; c < out.num_channels; ++c) {
                out.channels[static_cast<size_t>(c)][i] =
                    src[i * static_cast<size_t>(num_ch) + static_cast<size_t>(c)];
            }
        }
    } else {
        throw std::runtime_error("Unsupported WAV format (expected 16-bit PCM or 32-bit float)");
    }

    return out;
}

inline void writeWavFile16(const std::string& path, const WavAudio& wav) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Cannot open WAV file for writing: " + path);
    }

    const uint16_t num_ch = static_cast<uint16_t>(wav.num_channels);
    const size_t num_frames = wav.channels.empty() ? 0 : wav.channels[0].size();
    const uint32_t data_size = static_cast<uint32_t>(num_frames * num_ch * 2);
    const uint32_t riff_size = 36 + data_size;
    const uint32_t sr = static_cast<uint32_t>(wav.sample_rate);
    const uint32_t byte_rate = sr * num_ch * 2;
    const uint16_t block_align = static_cast<uint16_t>(num_ch * 2);
    const uint16_t bits = 16;

    auto writeU32 = [&](uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFF),
            static_cast<uint8_t>((v >> 8) & 0xFF),
            static_cast<uint8_t>((v >> 16) & 0xFF),
            static_cast<uint8_t>((v >> 24) & 0xFF)
        };
        f.write(reinterpret_cast<const char*>(b), 4);
    };
    auto writeU16 = [&](uint16_t v) {
        uint8_t b[2] = { static_cast<uint8_t>(v & 0xFF), static_cast<uint8_t>((v >> 8) & 0xFF) };
        f.write(reinterpret_cast<const char*>(b), 2);
    };

    f.write("RIFF", 4);
    writeU32(riff_size);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    writeU32(16);
    writeU16(1); // PCM
    writeU16(num_ch);
    writeU32(sr);
    writeU32(byte_rate);
    writeU16(block_align);
    writeU16(bits);
    f.write("data", 4);
    writeU32(data_size);

    std::vector<int16_t> interleaved(num_frames * num_ch);
    for (size_t i = 0; i < num_frames; ++i) {
        for (int c = 0; c < wav.num_channels; ++c) {
            const float s = std::clamp(wav.channels[static_cast<size_t>(c)][i] * 32768.0f, -32768.0f, 32767.0f);
            interleaved[i * num_ch + static_cast<size_t>(c)] = static_cast<int16_t>(std::lround(s));
        }
    }
    f.write(reinterpret_cast<const char*>(interleaved.data()), static_cast<std::streamsize>(data_size));
}

} // namespace fast_dpdfnet
