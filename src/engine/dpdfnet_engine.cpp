#include "engine/dpdfnet_engine.h"
#include "engine/base64.h"
#include "engine/ort_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <unordered_map>

namespace fast_dpdfnet {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

bool checkOrt(const OrtApi* api, OrtStatus* status, std::string* err_out) {
    if (status == nullptr) {
        return true;
    }
    if (err_out) {
        *err_out = api->GetErrorMessage(status);
    }
    api->ReleaseStatus(status);
    return false;
}

std::vector<float> parseCsvFloats(const std::string& csv) {
    std::vector<float> vals;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            vals.push_back(std::stof(item));
        }
    }
    return vals;
}

int parseIntOr(const std::unordered_map<std::string, std::string>& meta, const char* key, int fallback) {
    auto it = meta.find(key);
    if (it == meta.end() || it->second.empty()) {
        return fallback;
    }
    try {
        return std::stoi(it->second);
    } catch (...) {
        return fallback;
    }
}

inline float sanitizeSample(float x) {
    if (!std::isfinite(x)) return 0.0f;
    return std::clamp(x, -8.0f, 8.0f);
}

constexpr const char* kSeqBTInputNames[12] = {
    "erb_feat", "spec_feat", "spec_scaled",
    "erb_c0_buf", "df_c0_buf", "h_enc", "h_erb", "h_df",
    "df_convp_buf", "mask_spec_buf", "coefs_buf", "df_spec_buf"
};

constexpr const char* kSeqBTOutputNames[10] = {
    "spec_e",
    "erb_c0_buf_out", "df_c0_buf_out", "h_enc_out", "h_erb_out", "h_df_out",
    "df_convp_buf_out", "mask_spec_buf_out", "coefs_buf_out", "df_spec_buf_out"
};

constexpr const char* kT1InputNames[2] = { "spec", "state_in" };
constexpr const char* kT1OutputNames[2] = { "spec_e", "state_out" };

} // namespace

// ===========================================================================
// DPDFNetEngine
// ===========================================================================

DPDFNetEngine::~DPDFNetEngine() {
    releaseSession();
}

void DPDFNetEngine::releaseTensors() {
    if (!api_) return;
    for (int i = 0; i < 12; ++i) {
        if (bt_in_tensors_[i]) {
            api_->ReleaseValue(bt_in_tensors_[i]);
            bt_in_tensors_[i] = nullptr;
        }
    }
    for (int i = 0; i < 10; ++i) {
        if (bt_out_tensors_[i]) {
            api_->ReleaseValue(bt_out_tensors_[i]);
            bt_out_tensors_[i] = nullptr;
        }
    }
    if (t1_spec_in_tensor_) {
        api_->ReleaseValue(t1_spec_in_tensor_);
        t1_spec_in_tensor_ = nullptr;
    }
    if (t1_spec_out_tensor_) {
        api_->ReleaseValue(t1_spec_out_tensor_);
        t1_spec_out_tensor_ = nullptr;
    }
    if (t1_state_out_tensor_) {
        api_->ReleaseValue(t1_state_out_tensor_);
        t1_state_out_tensor_ = nullptr;
    }
    for (auto* v : t1_state_in_tensors_) {
        if (v) api_->ReleaseValue(v);
    }
    t1_state_in_tensors_.clear();
}

void DPDFNetEngine::releaseSession() {
    releaseTensors();
    if (api_) {
        if (session_) {
            api_->ReleaseSession(session_);
            session_ = nullptr;
        }
        if (mem_info_) {
            api_->ReleaseMemoryInfo(mem_info_);
            mem_info_ = nullptr;
        }
    }
    if (ort_acquired_) {
        OrtRuntime::instance().release();
        ort_acquired_ = false;
        env_ = nullptr;
        api_ = nullptr;
    }
    info_ = ModelInfo{};
}

bool DPDFNetEngine::loadModel(const std::filesystem::path& model_path, int intra_op_threads, std::string* err_out) {
    releaseSession();

    if (!OrtRuntime::instance().acquire(&api_, &env_, err_out)) {
        return false;
    }
    ort_acquired_ = true;

    OrtSessionOptions* opts = nullptr;
    if (!checkOrt(api_, api_->CreateSessionOptions(&opts), err_out)) {
        releaseSession();
        return false;
    }
    struct OptsGuard {
        const OrtApi* a;
        OrtSessionOptions* o;
        ~OptsGuard() { if (o) a->ReleaseSessionOptions(o); }
    } opts_guard{api_, opts};

    auto ignoreOrt = [&](OrtStatus* s) {
        if (s) api_->ReleaseStatus(s);
    };

    // Single-threaded intra/inter op prevents ORT worker threads from fighting the DAW audio thread
    ignoreOrt(api_->SetIntraOpNumThreads(opts, std::max(1, intra_op_threads)));
    ignoreOrt(api_->SetInterOpNumThreads(opts, 1));
    ignoreOrt(api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));
    ignoreOrt(api_->SetSessionExecutionMode(opts, ORT_SEQUENTIAL));
    ignoreOrt(api_->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0"));

    OrtSession* sess = nullptr;
    // std::filesystem::path::c_str() is wchar_t* on Windows and char* on Linux, matching ORTCHAR_T*!
    if (!checkOrt(api_, api_->CreateSession(env_, model_path.c_str(), opts, &sess), err_out)) {
        releaseSession();
        return false;
    }
    session_ = sess;

    if (!checkOrt(api_, api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_), err_out)) {
        releaseSession();
        return false;
    }

    // Read custom metadata map
    OrtAllocator* allocator = nullptr;
    if (!checkOrt(api_, api_->GetAllocatorWithDefaultOptions(&allocator), err_out)) {
        releaseSession();
        return false;
    }

    OrtModelMetadata* metadata = nullptr;
    if (!checkOrt(api_, api_->SessionGetModelMetadata(session_, &metadata), err_out)) {
        releaseSession();
        return false;
    }
    struct MetaGuard {
        const OrtApi* a;
        OrtModelMetadata* m;
        ~MetaGuard() { if (m) a->ReleaseModelMetadata(m); }
    } meta_guard{api_, metadata};

    char** keys = nullptr;
    int64_t num_keys = 0;
    std::unordered_map<std::string, std::string> meta_map;
    if (checkOrt(api_, api_->ModelMetadataGetCustomMetadataMapKeys(metadata, allocator, &keys, &num_keys), nullptr)) {
        for (int64_t i = 0; i < num_keys; ++i) {
            char* val = nullptr;
            if (checkOrt(api_, api_->ModelMetadataLookupCustomMetadataMap(metadata, allocator, keys[i], &val), nullptr) && val) {
                meta_map[keys[i]] = val;
                ignoreOrt(api_->AllocatorFree(allocator, val));
            }
            ignoreOrt(api_->AllocatorFree(allocator, keys[i]));
        }
        if (keys) {
            ignoreOrt(api_->AllocatorFree(allocator, keys));
        }
    }

    info_.path = model_path;
    info_.profile = meta_map.count("profile") ? meta_map["profile"] : "";
    info_.sample_rate = parseIntOr(meta_map, "sample_rate", 16000);
    info_.n_fft = parseIntOr(meta_map, "n_fft", 320);
    info_.hop_length = parseIntOr(meta_map, "hop_length", info_.n_fft / 2);
    info_.freq_bins = parseIntOr(meta_map, "freq_bins", info_.n_fft / 2 + 1);
    info_.erb_bins = parseIntOr(meta_map, "erb_bins", 32);
    info_.spec_bins = parseIntOr(meta_map, "spec_bins", 96);
    info_.spec_lookahead_frames = 4; // Verified exact complex-spectrum alignment (mask_spec_buf=2 + df_spec_buf=2)
    info_.lookahead_frames = 5;      // 4 STFT frames + 1 OLA hop = exact time-domain alignment

    if (meta_map.count("erb_norm_init")) {
        erb_init_ = parseCsvFloats(meta_map["erb_norm_init"]);
    }
    if (meta_map.count("spec_norm_init")) {
        spec_init_ = parseCsvFloats(meta_map["spec_norm_init"]);
    }

    const auto fmt_it = meta_map.find("fast_dpdfnet_format");
    if (fmt_it != meta_map.end() && fmt_it->second == "seq_bt_v1") {
        info_.format = ModelFormat::SeqBT;
        info_.fixed_t = parseIntOr(meta_map, "fast_dpdfnet_fixed_t", 0);

        auto fb_it = meta_map.find("erb_fb_f32_b64");
        if (fb_it == meta_map.end() || fb_it->second.empty()) {
            if (err_out) *err_out = "seq_bt_v1 model missing erb_fb_f32_b64 metadata";
            releaseSession();
            return false;
        }
        try {
            const auto bytes = decodeBase64(fb_it->second);
            const size_t expected_floats = static_cast<size_t>(info_.freq_bins) * static_cast<size_t>(info_.erb_bins);
            if (bytes.size() != expected_floats * sizeof(float)) {
                if (err_out) *err_out = "erb_fb_f32_b64 byte size mismatch";
                releaseSession();
                return false;
            }
            erb_fb_.resize(expected_floats);
            std::memcpy(erb_fb_.data(), bytes.data(), bytes.size());
        } catch (const std::exception& e) {
            if (err_out) *err_out = e.what();
            releaseSession();
            return false;
        }
        if (static_cast<int>(erb_init_.size()) != info_.erb_bins || static_cast<int>(spec_init_.size()) != info_.spec_bins) {
            if (err_out) *err_out = "seq_bt_v1 model missing or malformed erb_norm_init / spec_norm_init";
            releaseSession();
            return false;
        }
    } else {
        info_.format = ModelFormat::T1;
        info_.fixed_t = 1;
        info_.state_size = parseIntOr(meta_map, "state_size", 0);

        if (info_.state_size <= 0) {
            OrtTypeInfo* ti = nullptr;
            if (checkOrt(api_, api_->SessionGetInputTypeInfo(session_, 1, &ti), nullptr) && ti) {
                const OrtTensorTypeAndShapeInfo* tsi = nullptr;
                if (checkOrt(api_, api_->CastTypeInfoToTensorInfo(ti, &tsi), nullptr) && tsi) {
                    size_t dims_count = 0;
                    if (checkOrt(api_, api_->GetDimensionsCount(tsi, &dims_count), nullptr) && dims_count > 0) {
                        std::vector<int64_t> dims(dims_count);
                        if (checkOrt(api_, api_->GetDimensions(tsi, dims.data(), dims_count), nullptr)) {
                            int64_t total = 1;
                            for (int64_t d : dims) {
                                if (d > 0) total *= d;
                            }
                            info_.state_size = static_cast<int>(total);
                        }
                    }
                }
                api_->ReleaseTypeInfo(ti);
            }
        }
        if (info_.state_size <= 0) {
            if (err_out) *err_out = "Could not determine state_size for T=1 DPDFNet model";
            releaseSession();
            return false;
        }
    }

    vorbis_win_ = makeVorbisWindow(info_.n_fft);
    fft_.prepare(info_.n_fft);
    frame_buf_.resize(static_cast<size_t>(info_.n_fft), 0.0f);
    fft_buf_.resize(static_cast<size_t>(info_.freq_bins) * 2, 0.0f);
    pwr_buf_.resize(static_cast<size_t>(info_.freq_bins), 0.0f);

    return true;
}

void DPDFNetEngine::prepare(int num_channels, int requested_chunk_frames) {
    num_channels_ = std::max(1, num_channels);
    if (!isLoaded()) {
        chunk_frames_ = std::max(1, requested_chunk_frames);
        return;
    }

    if (info_.format == ModelFormat::SeqBT) {
        if (info_.fixed_t > 0) {
            chunk_frames_ = info_.fixed_t;
        } else {
            chunk_frames_ = std::clamp(requested_chunk_frames, 1, 20);
        }
    } else {
        chunk_frames_ = 1;
    }

    const int tail_len = info_.n_fft - info_.hop_length;
    stft_tail_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(tail_len), 0.0f));
    ola_tail_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(info_.hop_length), 0.0f));

    const size_t hist_elems = static_cast<size_t>(info_.spec_lookahead_frames) * static_cast<size_t>(info_.freq_bins) * 2;
    spec_hist_.assign(static_cast<size_t>(num_channels_), std::vector<float>(hist_elems, 0.0f));
    spec_hist_pos_.assign(static_cast<size_t>(num_channels_), 0);
    gain_smooth_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(info_.freq_bins), 1.0f));
    room_envelopes_.assign(static_cast<size_t>(num_channels_), RoomEnvelope{});

    allocateTensors();
    resetState();
}

void DPDFNetEngine::allocateTensors() {
    releaseTensors();
    if (!isLoaded()) return;

    auto make_tensor = [&](std::vector<float>& vec, const std::vector<int64_t>& shape) -> OrtValue* {
        size_t elems = 1;
        for (int64_t d : shape) elems *= static_cast<size_t>(d);
        vec.assign(elems, 0.0f);
        OrtValue* val = nullptr;
        OrtStatus* st = api_->CreateTensorWithDataAsOrtValue(
            mem_info_, vec.data(), elems * sizeof(float),
            shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &val);
        if (st) {
            api_->ReleaseStatus(st);
            return nullptr;
        }
        return val;
    };

    const int64_t B = num_channels_;
    const int64_t T = chunk_frames_;

    if (info_.format == ModelFormat::SeqBT) {
        erb_st_.resize(static_cast<size_t>(B * info_.erb_bins), 0.0f);
        spec_st_.resize(static_cast<size_t>(B * info_.spec_bins), 0.0f);

        bt_in_tensors_[0] = make_tensor(bt_erb_feat_, {B, 1, T, 32});
        bt_in_tensors_[1] = make_tensor(bt_spec_feat_, {B, 2, T, 96});
        bt_in_tensors_[2] = make_tensor(bt_spec_scaled_, {B, T, 161, 2});
        bt_out_tensors_[0] = make_tensor(bt_spec_e_, {B, T, 161, 2});

        const std::vector<int64_t> state_shapes[9] = {
            {B, 1, 2, 32},      // erb_c0_buf
            {B, 2, 2, 96},      // df_c0_buf
            {1, B, 256},        // h_enc
            {2, B, 256},        // h_erb
            {2, B, 256},        // h_df
            {B, 64, 4, 96},     // df_convp_buf
            {B, 2, 161, 2},     // mask_spec_buf
            {B, 2, 96, 5, 2},   // coefs_buf
            {B, 4, 161, 2}      // df_spec_buf
        };

        for (int i = 0; i < 9; ++i) {
            bt_in_tensors_[3 + i] = make_tensor(bt_state_in_[i], state_shapes[i]);
            bt_out_tensors_[1 + i] = make_tensor(bt_state_out_[i], state_shapes[i]);
        }
    } else {
        const int64_t F = info_.freq_bins;
        const int64_t S = info_.state_size;
        t1_spec_in_tensor_ = make_tensor(t1_spec_in_, {1, 1, F, 2});
        t1_spec_out_tensor_ = make_tensor(t1_spec_out_, {1, 1, F, 2});
        t1_state_out_tensor_ = make_tensor(t1_state_tmp_out_, {S});

        t1_states_.resize(static_cast<size_t>(B));
        t1_state_in_tensors_.resize(static_cast<size_t>(B), nullptr);
        for (int b = 0; b < num_channels_; ++b) {
            t1_state_in_tensors_[static_cast<size_t>(b)] = make_tensor(t1_states_[static_cast<size_t>(b)], {S});
        }
    }
}

void DPDFNetEngine::resetState() {
    for (auto& v : stft_tail_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : ola_tail_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : spec_hist_) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(spec_hist_pos_.begin(), spec_hist_pos_.end(), 0);
    for (auto& v : gain_smooth_) std::fill(v.begin(), v.end(), 1.0f);
    std::fill(room_envelopes_.begin(), room_envelopes_.end(), RoomEnvelope{});

    if (!isLoaded()) return;

    if (info_.format == ModelFormat::SeqBT) {
        for (int b = 0; b < num_channels_; ++b) {
            std::copy(erb_init_.begin(), erb_init_.end(), erb_st_.begin() + b * info_.erb_bins);
            std::copy(spec_init_.begin(), spec_init_.end(), spec_st_.begin() + b * info_.spec_bins);
        }
        for (int i = 0; i < 9; ++i) {
            std::fill(bt_state_in_[i].begin(), bt_state_in_[i].end(), 0.0f);
            std::fill(bt_state_out_[i].begin(), bt_state_out_[i].end(), 0.0f);
        }
    } else {
        for (int b = 0; b < num_channels_; ++b) {
            auto& st = t1_states_[static_cast<size_t>(b)];
            std::fill(st.begin(), st.end(), 0.0f);
            if (erb_init_.size() + spec_init_.size() <= st.size()) {
                std::copy(erb_init_.begin(), erb_init_.end(), st.begin());
                std::copy(spec_init_.begin(), spec_init_.end(), st.begin() + static_cast<ptrdiff_t>(erb_init_.size()));
            }
        }
    }
}

float DPDFNetEngine::RoomEnvelope::update(const float* dry, const float* enhanced, size_t count) {
    float dry_power = 0.0f;
    float wet_power = 0.0f;
    for (size_t idx = 0; idx < count; ++idx) {
        dry_power += dry[idx] * dry[idx];
        wet_power += enhanced[idx] * enhanced[idx];
    }
    peak_power = std::max(wet_power, 0.87f * peak_power);
    if (peak_power < 1e-16f) {
        peak_power = 0.0f;
        suppression = 0.0f;
        return 0.0f;
    }
    const float decay = std::clamp(1.0f - 6.0f * wet_power / (peak_power + 1e-16f), 0.0f, 1.0f);
    const float rejected = std::clamp(1.0f - wet_power / (dry_power + 1e-16f), 0.0f, 1.0f);
    const float target = decay * rejected;
    suppression += (target > suppression ? 0.28f : 0.95f) * (target - suppression);
    return suppression;
}

void DPDFNetEngine::applySpectralPostControl(
    int ch,
    const float* spec_in_cur,
    float* spec_enh_inout,
    float max_reduction_db,
    float smoothness) {
    const int n_bins = info_.freq_bins;
    const int hist_len = info_.spec_lookahead_frames;
    const size_t frame_floats = static_cast<size_t>(n_bins) * 2;
    const size_t c = static_cast<size_t>(ch);

    int& pos = spec_hist_pos_[c];
    // The slot at `pos` currently holds the spectrum from `hist_len` frames ago —
    // which is phase-aligned with `spec_enh_inout`!
    float* slot = &spec_hist_[c][static_cast<size_t>(pos) * frame_floats];

    const float tail = room_envelopes_[c].update(slot, spec_enh_inout, frame_floats);
    const bool bypass_post = (max_reduction_db >= 59.5f && smoothness <= 0.001f && dereverb_ == 0.0f);
    if (max_reduction_db <= 0.01f) {
        // 0 dB max reduction: exact phase-coherent pass-through of aligned input spectrum
        std::memcpy(spec_enh_inout, slot, frame_floats * sizeof(float));
        std::fill(gain_smooth_[c].begin(), gain_smooth_[c].end(), 1.0f);
    } else if (!bypass_post) {
        const float g_min = (max_reduction_db >= 59.5f)
            ? 0.0f
            : std::pow(10.0f, -std::clamp(max_reduction_db, 0.0f, 60.0f) / 20.0f);
        const float sm = std::clamp(smoothness, 0.0f, 1.0f);
        // Fast attack so vocals/transients open immediately; smooth release prevents breath/tail chopping
        const float alpha_atk = 0.20f * sm;
        const float alpha_rel = 0.85f * sm;

        float* gs = gain_smooth_[c].data();

        for (int f = 0; f < n_bins; ++f) {
            const float or_re = slot[2 * f];
            const float or_im = slot[2 * f + 1];
            const float en_re = spec_enh_inout[2 * f];
            const float en_im = spec_enh_inout[2 * f + 1];

            const float mag_orig = std::sqrt(or_re * or_re + or_im * or_im);
            const float mag_enh = std::sqrt(en_re * en_re + en_im * en_im);

            const float g_model = (mag_orig > 1e-8f) ? std::min(1.0f, mag_enh / mag_orig) : 1.0f;
            const float g_clamped = std::max(g_model * (1.0f - dereverb_ * tail), g_min);

            const float prev = gs[f];
            const float alpha = (g_clamped > prev) ? alpha_atk : alpha_rel;
            const float g_target = alpha * prev + (1.0f - alpha) * g_clamped;
            gs[f] = g_target;

            if (g_target >= g_model) {
                // Blend back just enough phase-aligned original spectrum to meet the gain floor/smoothing
                const float denom = 1.0f - g_model;
                const float beta = (denom > 1e-6f) ? std::clamp((g_target - g_model) / denom, 0.0f, 1.0f) : 0.0f;
                spec_enh_inout[2 * f] = en_re + beta * (or_re - en_re);
                spec_enh_inout[2 * f + 1] = en_im + beta * (or_im - en_im);
            } else if (g_model > 1e-6f) {
                const float scale = std::clamp(g_target / g_model, 0.0f, 1.0f);
                spec_enh_inout[2 * f] = en_re * scale;
                spec_enh_inout[2 * f + 1] = en_im * scale;
            }
        }
    } else {
        std::fill(gain_smooth_[c].begin(), gain_smooth_[c].end(), 1.0f);
    }

    // Store current frame's raw input spectrum into ring buffer for 4 frames ahead
    std::memcpy(slot, spec_in_cur, frame_floats * sizeof(float));
    pos = (pos + 1 >= hist_len) ? 0 : (pos + 1);
}

bool DPDFNetEngine::processChunk(
    const float* const* in_channels,
    float* const* out_channels,
    float max_reduction_db,
    float smoothness,
    float dereverb) {
    dereverb_ = std::clamp(dereverb, 0.0f, 1.0f);
    if (!isLoaded()) {
        const int n = chunkSamples();
        for (int b = 0; b < num_channels_; ++b) {
            std::memcpy(out_channels[b], in_channels[b], static_cast<size_t>(n) * sizeof(float));
        }
        return true;
    }

    if (info_.format == ModelFormat::SeqBT) {
        return processChunkSeqBT(in_channels, out_channels, max_reduction_db, smoothness);
    }
    return processChunkT1(in_channels, out_channels, max_reduction_db, smoothness);
}

bool DPDFNetEngine::processChunkSeqBT(
    const float* const* in_channels,
    float* const* out_channels,
    float max_reduction_db,
    float smoothness) {
    const int B = num_channels_;
    const int T = chunk_frames_;
    constexpr int kHop = 160;
    constexpr int kBins = 161;
    constexpr int kErb = 32;
    constexpr int kSpec = 96;
    constexpr float kScale = 0.003125f;
    constexpr float kInvScale = 320.0f;
    constexpr float kLog10Factor = 10.0f / 2.3025851249694824f;
    constexpr float kAlpha = 0.9800000190734863f;
    constexpr float kOneMinusAlpha = 0.019999999552965164f;

    // 1. STFT + exact fast-dpdfnet feature extraction for all B channels and T frames
    for (int b = 0; b < B; ++b) {
        const float* pcm = in_channels[b];
        auto& tail = stft_tail_[static_cast<size_t>(b)];
        float* erb_s = &erb_st_[static_cast<size_t>(b * kErb)];
        float* spec_s = &spec_st_[static_cast<size_t>(b * kSpec)];

        for (int t = 0; t < T; ++t) {
            const float* cur_hop = pcm + t * kHop;
            if (t == 0) {
                for (int i = 0; i < kHop; ++i) {
                    frame_buf_[static_cast<size_t>(i)] = tail[static_cast<size_t>(i)] * vorbis_win_[static_cast<size_t>(i)];
                }
            } else {
                const float* prev_hop = pcm + (t - 1) * kHop;
                for (int i = 0; i < kHop; ++i) {
                    frame_buf_[static_cast<size_t>(i)] = prev_hop[i] * vorbis_win_[static_cast<size_t>(i)];
                }
            }
            for (int i = 0; i < kHop; ++i) {
                frame_buf_[static_cast<size_t>(kHop + i)] = cur_hop[i] * vorbis_win_[static_cast<size_t>(kHop + i)];
            }

            fft_.forward(frame_buf_.data(), fft_buf_.data());

            // spec_scaled: [B, T, 161, 2]
            float* sc_dst = &bt_spec_scaled_[static_cast<size_t>(((b * T + t) * kBins) * 2)];
            for (int f = 0; f < kBins; ++f) {
                const float re = fft_buf_[static_cast<size_t>(2 * f)] * kScale;
                const float im = fft_buf_[static_cast<size_t>(2 * f + 1)] * kScale;
                sc_dst[2 * f] = re;
                sc_dst[2 * f + 1] = im;
                pwr_buf_[static_cast<size_t>(f)] = re * re + im * im;
            }

            // erb_feat: [B, 1, T, 32]
            float* erb_dst = &bt_erb_feat_[static_cast<size_t>((b * T + t) * kErb)];
            for (int e = 0; e < kErb; ++e) {
                float acc = 0.0f;
                for (int f = 0; f < kBins; ++f) {
                    acc += pwr_buf_[static_cast<size_t>(f)] * erb_fb_[static_cast<size_t>(f * kErb + e)];
                }
                const float erb_raw = std::log(acc + 1e-10f) * kLog10Factor;
                erb_s[e] = erb_s[e] * kAlpha + erb_raw * kOneMinusAlpha;
                erb_dst[e] = (erb_raw - erb_s[e]) * 0.025f;
            }

            // spec_feat: [B, 2, T, 96] (channel 0 = real, channel 1 = imag)
            float* sf_re = &bt_spec_feat_[static_cast<size_t>(((b * 2 + 0) * T + t) * kSpec)];
            float* sf_im = &bt_spec_feat_[static_cast<size_t>(((b * 2 + 1) * T + t) * kSpec)];
            for (int f = 0; f < kSpec; ++f) {
                const float mag = std::sqrt(pwr_buf_[static_cast<size_t>(f)]);
                spec_s[f] = spec_s[f] * kAlpha + mag * kOneMinusAlpha;
                const float inv_std = 1.0f / std::sqrt(spec_s[f] + 1e-12f);
                sf_re[f] = sc_dst[2 * f] * inv_std;
                sf_im[f] = sc_dst[2 * f + 1] * inv_std;
            }
        }

        // Update STFT tail with last hop of chunk
        std::memcpy(tail.data(), pcm + (T - 1) * kHop, static_cast<size_t>(kHop) * sizeof(float));
    }

    // 2. Single batched ONNX Runtime pass across all B channels & T frames
    OrtStatus* st = api_->Run(
        session_,
        nullptr,
        kSeqBTInputNames,
        bt_in_tensors_,
        12,
        kSeqBTOutputNames,
        10,
        bt_out_tensors_);
    if (st != nullptr) {
        api_->ReleaseStatus(st);
        for (int b = 0; b < B; ++b) {
            std::memcpy(out_channels[b], in_channels[b], static_cast<size_t>(T * kHop) * sizeof(float));
        }
        return false;
    }

    // Copy updated recurrent states back into input buffers (total ~150 KB/ch)
    for (int i = 0; i < 9; ++i) {
        std::memcpy(bt_state_in_[i].data(), bt_state_out_[i].data(), bt_state_in_[i].size() * sizeof(float));
    }

    // 3. Spectral attenuation limit / smoothing + ISTFT + Vorbis synthesis window + Overlap-Add
    for (int b = 0; b < B; ++b) {
        float* out = out_channels[b];
        auto& ola = ola_tail_[static_cast<size_t>(b)];
        for (int t = 0; t < T; ++t) {
            // Unscale bt_spec_scaled_ back to raw FFT units for spectral floor comparison
            const float* sc_src = &bt_spec_scaled_[static_cast<size_t>(((b * T + t) * kBins) * 2)];
            for (int f = 0; f < kBins * 2; ++f) {
                fft_buf_[static_cast<size_t>(f)] = sc_src[f] * kInvScale;
            }

            float* spec_e = &bt_spec_e_[static_cast<size_t>(((b * T + t) * kBins) * 2)];
            applySpectralPostControl(b, fft_buf_.data(), spec_e, max_reduction_db, smoothness);

            fft_.inverse(spec_e, frame_buf_.data());

            float* dst_hop = out + t * kHop;
            for (int i = 0; i < kHop; ++i) {
                const float s = frame_buf_[static_cast<size_t>(i)] * vorbis_win_[static_cast<size_t>(i)];
                dst_hop[i] = sanitizeSample(ola[static_cast<size_t>(i)] + s);
            }
            for (int i = 0; i < kHop; ++i) {
                ola[static_cast<size_t>(i)] =
                    frame_buf_[static_cast<size_t>(kHop + i)] * vorbis_win_[static_cast<size_t>(kHop + i)];
            }
        }
    }

    return true;
}

bool DPDFNetEngine::processChunkT1(
    const float* const* in_channels,
    float* const* out_channels,
    float max_reduction_db,
    float smoothness) {
    const int B = num_channels_;
    const int n_fft = info_.n_fft;
    const int hop = info_.hop_length;
    const int tail_len = n_fft - hop;

    for (int b = 0; b < B; ++b) {
        const float* pcm = in_channels[b];
        float* out = out_channels[b];
        auto& tail = stft_tail_[static_cast<size_t>(b)];
        auto& ola = ola_tail_[static_cast<size_t>(b)];

        for (int i = 0; i < tail_len; ++i) {
            frame_buf_[static_cast<size_t>(i)] = tail[static_cast<size_t>(i)] * vorbis_win_[static_cast<size_t>(i)];
        }
        for (int i = 0; i < hop; ++i) {
            frame_buf_[static_cast<size_t>(tail_len + i)] = pcm[i] * vorbis_win_[static_cast<size_t>(tail_len + i)];
        }

        if (hop >= tail_len) {
            std::memcpy(tail.data(), pcm + (hop - tail_len), static_cast<size_t>(tail_len) * sizeof(float));
        } else {
            const int keep = tail_len - hop;
            std::memmove(tail.data(), tail.data() + hop, static_cast<size_t>(keep) * sizeof(float));
            std::memcpy(tail.data() + keep, pcm, static_cast<size_t>(hop) * sizeof(float));
        }

        fft_.forward(frame_buf_.data(), t1_spec_in_.data());

        const OrtValue* ins[2] = { t1_spec_in_tensor_, t1_state_in_tensors_[static_cast<size_t>(b)] };
        OrtValue* outs[2] = { t1_spec_out_tensor_, t1_state_out_tensor_ };

        OrtStatus* st = api_->Run(session_, nullptr, kT1InputNames, ins, 2, kT1OutputNames, 2, outs);
        if (st != nullptr) {
            api_->ReleaseStatus(st);
            std::memcpy(out, pcm, static_cast<size_t>(hop) * sizeof(float));
            continue;
        }

        std::memcpy(
            t1_states_[static_cast<size_t>(b)].data(),
            t1_state_tmp_out_.data(),
            t1_state_tmp_out_.size() * sizeof(float));

        applySpectralPostControl(b, t1_spec_in_.data(), t1_spec_out_.data(), max_reduction_db, smoothness);

        fft_.inverse(t1_spec_out_.data(), frame_buf_.data());

        for (int i = 0; i < hop; ++i) {
            const float s = frame_buf_[static_cast<size_t>(i)] * vorbis_win_[static_cast<size_t>(i)];
            out[i] = sanitizeSample(ola[static_cast<size_t>(i)] + s);
        }
        for (int i = 0; i < hop; ++i) {
            ola[static_cast<size_t>(i)] =
                frame_buf_[static_cast<size_t>(hop + i)] * vorbis_win_[static_cast<size_t>(hop + i)];
        }
    }

    return true;
}

// ===========================================================================
// DenoiserPipeline::RingFIFO & BiquadHPF
// ===========================================================================

void DenoiserPipeline::RingFIFO::allocate(int cap) {
    capacity = std::max(1, cap);
    buf.assign(static_cast<size_t>(capacity), 0.0f);
    clear();
}

void DenoiserPipeline::RingFIFO::clear() {
    read_pos = 0;
    write_pos = 0;
    count = 0;
}

void DenoiserPipeline::RingFIFO::pushZeros(int n) {
    for (int i = 0; i < n && count < capacity; ++i) {
        buf[static_cast<size_t>(write_pos)] = 0.0f;
        write_pos = (write_pos + 1 == capacity) ? 0 : write_pos + 1;
        ++count;
    }
}

void DenoiserPipeline::RingFIFO::push(const float* data, int n) {
    if (n <= 0) return;
    const int avail = capacity - count;
    const int to_write = std::min(n, avail);
    const int first = std::min(to_write, capacity - write_pos);
    std::memcpy(&buf[static_cast<size_t>(write_pos)], data, static_cast<size_t>(first) * sizeof(float));
    const int second = to_write - first;
    if (second > 0) {
        std::memcpy(&buf[0], data + first, static_cast<size_t>(second) * sizeof(float));
    }
    write_pos = (write_pos + to_write) % capacity;
    count += to_write;
}

void DenoiserPipeline::RingFIFO::pop(float* dst, int n) {
    if (n <= 0) return;
    const int to_read = std::min(n, count);
    const int first = std::min(to_read, capacity - read_pos);
    std::memcpy(dst, &buf[static_cast<size_t>(read_pos)], static_cast<size_t>(first) * sizeof(float));
    const int second = to_read - first;
    if (second > 0) {
        std::memcpy(dst + first, &buf[0], static_cast<size_t>(second) * sizeof(float));
    }
    read_pos = (read_pos + to_read) % capacity;
    count -= to_read;
    if (to_read < n) {
        std::memset(dst + to_read, 0, static_cast<size_t>(n - to_read) * sizeof(float));
    }
}

void DenoiserPipeline::BiquadHPF::configure(double sample_rate, double cutoff_hz) {
    const double fc = std::clamp(cutoff_hz, 100.0, 0.45 * sample_rate);
    const double w0 = 2.0 * kPi * fc / sample_rate;
    const double cosw = std::cos(w0);
    const double sinw = std::sin(w0);
    constexpr double q = 0.7071067811865475; // Butterworth (cascaded = 24 dB/oct Linkwitz-Riley)
    const double alpha = sinw / (2.0 * q);
    const double a0 = 1.0 + alpha;
    b0 = static_cast<float>((1.0 + cosw) * 0.5 / a0);
    b1 = static_cast<float>(-(1.0 + cosw) / a0);
    b2 = b0;
    a1 = static_cast<float>(-2.0 * cosw / a0);
    a2 = static_cast<float>((1.0 - alpha) / a0);
    reset();
}

// ===========================================================================
// DenoiserPipeline
// ===========================================================================

bool DenoiserPipeline::loadModel(const std::filesystem::path& model_path, int intra_op_threads, std::string* err_out) {
    return engine_.loadModel(model_path, intra_op_threads, err_out);
}

void DenoiserPipeline::prepare(double host_sample_rate, int num_channels, int max_block_size, int requested_chunk_frames) {
    host_sample_rate_ = std::max(8000.0, host_sample_rate);
    num_channels_ = std::clamp(num_channels, 1, 2);
    max_block_size_ = std::max(64, max_block_size);

    engine_.prepare(num_channels_, requested_chunk_frames);

    const double model_sr = engine_.isLoaded() ? static_cast<double>(engine_.info().sample_rate) : host_sample_rate_;
    down_resampler_.prepare(host_sample_rate_, model_sr, num_channels_);
    up_resampler_.prepare(model_sr, host_sample_rate_, num_channels_);

    const int chunk_model_samples = engine_.chunkSamples();
    const double sr_ratio = host_sample_rate_ / model_sr;
    const int chunk_host_samples = static_cast<int>(std::ceil(static_cast<double>(chunk_model_samples) * sr_ratio));

    // Priming guarantees host_out_fifo_ never underflows for any DAW block size.
    priming_samples_ = engine_.isLoaded() ? (chunk_host_samples + 8) : 0;

    if (engine_.isLoaded()) {
        const double down_delay_host = down_resampler_.latencyInputSamples();
        const double model_delay_host = static_cast<double>(engine_.modelLookaheadSamples()) * sr_ratio;
        const double up_delay_host = up_resampler_.latencyOutputSamples();
        total_latency_samples_ = static_cast<int>(std::lround(
            static_cast<double>(priming_samples_) + down_delay_host + model_delay_host + up_delay_host));
    } else {
        total_latency_samples_ = 0;
    }

    // Enable high-band vocal air preservation when host_sr exceeds model_sr (e.g. 48kHz DAW + 16kHz model)
    has_air_band_ = engine_.isLoaded() && (host_sample_rate_ > model_sr * 1.15);
    air_hpf_1_.resize(static_cast<size_t>(num_channels_));
    air_hpf_2_.resize(static_cast<size_t>(num_channels_));
    const double air_cutoff = 0.44 * model_sr; // ~7.04 kHz for 16 kHz models
    for (int ch = 0; ch < num_channels_; ++ch) {
        air_hpf_1_[static_cast<size_t>(ch)].configure(host_sample_rate_, air_cutoff);
        air_hpf_2_[static_cast<size_t>(ch)].configure(host_sample_rate_, air_cutoff);
    }
    env_dry_low_.assign(static_cast<size_t>(num_channels_), 0.0f);
    env_wet_low_.assign(static_cast<size_t>(num_channels_), 0.0f);
    air_gain_smooth_.assign(static_cast<size_t>(num_channels_), 1.0f);
    env_atk_coeff_ = static_cast<float>(std::exp(-1.0 / (0.005 * host_sample_rate_))); // 5 ms attack
    env_rel_coeff_ = static_cast<float>(std::exp(-1.0 / (0.080 * host_sample_rate_))); // 80 ms release

    const int max_down_out = down_resampler_.maxOutputFrames(max_block_size_);
    const int max_up_out = up_resampler_.maxOutputFrames(chunk_model_samples);

    gain_in_buf_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(max_block_size_), 0.0f));
    resampled_in_buf_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(max_down_out), 0.0f));
    model_chunk_in_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(chunk_model_samples), 0.0f));
    model_chunk_out_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(chunk_model_samples), 0.0f));
    resampled_out_buf_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(max_up_out), 0.0f));
    wet_out_buf_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(max_block_size_), 0.0f));
    dry_delayed_buf_.assign(static_cast<size_t>(num_channels_), std::vector<float>(static_cast<size_t>(max_block_size_), 0.0f));

    ptr_in_const_.resize(static_cast<size_t>(num_channels_));
    ptr_in_mut_.resize(static_cast<size_t>(num_channels_));
    ptr_model_in_const_.resize(static_cast<size_t>(num_channels_));
    ptr_model_out_mut_.resize(static_cast<size_t>(num_channels_));
    ptr_model_out_const_.resize(static_cast<size_t>(num_channels_));
    ptr_resamp_in_mut_.resize(static_cast<size_t>(num_channels_));
    ptr_resamp_out_mut_.resize(static_cast<size_t>(num_channels_));

    for (int ch = 0; ch < num_channels_; ++ch) {
        const size_t c = static_cast<size_t>(ch);
        ptr_in_const_[c] = gain_in_buf_[c].data();
        ptr_in_mut_[c] = gain_in_buf_[c].data();
        ptr_model_in_const_[c] = model_chunk_in_[c].data();
        ptr_model_out_mut_[c] = model_chunk_out_[c].data();
        ptr_model_out_const_[c] = model_chunk_out_[c].data();
        ptr_resamp_in_mut_[c] = resampled_in_buf_[c].data();
        ptr_resamp_out_mut_[c] = resampled_out_buf_[c].data();
    }

    const int model_fifo_cap = max_down_out + chunk_model_samples * 4 + 256;
    const int host_fifo_cap = priming_samples_ + max_block_size_ + max_up_out * 4 + 256;
    const int dry_fifo_cap = total_latency_samples_ + max_block_size_ + 256;

    model_in_fifo_.resize(static_cast<size_t>(num_channels_));
    host_out_fifo_.resize(static_cast<size_t>(num_channels_));
    dry_delay_fifo_.resize(static_cast<size_t>(num_channels_));
    for (int ch = 0; ch < num_channels_; ++ch) {
        model_in_fifo_[static_cast<size_t>(ch)].allocate(model_fifo_cap);
        host_out_fifo_[static_cast<size_t>(ch)].allocate(host_fifo_cap);
        dry_delay_fifo_[static_cast<size_t>(ch)].allocate(dry_fifo_cap);
    }

    reset();
}

void DenoiserPipeline::reset() {
    engine_.resetState();
    down_resampler_.reset();
    up_resampler_.reset();
    for (int ch = 0; ch < num_channels_; ++ch) {
        const size_t c = static_cast<size_t>(ch);
        model_in_fifo_[c].clear();
        host_out_fifo_[c].clear();
        dry_delay_fifo_[c].clear();
        if (priming_samples_ > 0) {
            host_out_fifo_[c].pushZeros(priming_samples_);
        }
        if (total_latency_samples_ > 0) {
            dry_delay_fifo_[c].pushZeros(total_latency_samples_);
        }
        air_hpf_1_[c].reset();
        air_hpf_2_[c].reset();
        env_dry_low_[c] = 0.0f;
        env_wet_low_[c] = 0.0f;
        air_gain_smooth_[c] = 1.0f;
    }
    params_initialized_ = false;
}

void DenoiserPipeline::process(
    const float* const* in_channels,
    float* const* out_channels,
    int num_samples,
    const DenoiseParams& params) {
    if (num_samples <= 0) return;

    int pos = 0;
    while (pos < num_samples) {
        const int block = std::min(num_samples - pos, max_block_size_);
        processSubBlock(in_channels, out_channels, pos, block, params);
        pos += block;
    }
}

void DenoiserPipeline::processSubBlock(
    const float* const* in_channels,
    float* const* out_channels,
    int offset,
    int count,
    const DenoiseParams& params) {
    const float target_bypass = params.bypass ? 1.0f : 0.0f;
    if (!params_initialized_) {
        cur_in_gain_ = params.input_gain_lin;
        cur_out_gain_ = params.output_gain_lin;
        cur_mix_ = params.wet_mix;
        cur_air_ = params.air_preserve;
        cur_bypass_fade_ = target_bypass;
        params_initialized_ = true;
    }

    // If no model is loaded, safely pass through dry audio (respecting gains when not bypassed)
    if (!engine_.isLoaded()) {
        const float step_in = (params.input_gain_lin - cur_in_gain_) / static_cast<float>(count);
        const float step_out = (params.output_gain_lin - cur_out_gain_) / static_cast<float>(count);
        const float step_byp = (target_bypass - cur_bypass_fade_) / static_cast<float>(count);
        for (int ch = 0; ch < num_channels_; ++ch) {
            const float* src = in_channels[ch] + offset;
            float* dst = out_channels[ch] + offset;
            float gi = cur_in_gain_;
            float go = cur_out_gain_;
            float bf = cur_bypass_fade_;
            for (int i = 0; i < count; ++i) {
                gi += step_in;
                go += step_out;
                bf += step_byp;
                const float dry = src[i];
                const float proc = dry * gi * go;
                dst[i] = proc * (1.0f - bf) + dry * bf;
            }
        }
        cur_in_gain_ = params.input_gain_lin;
        cur_out_gain_ = params.output_gain_lin;
        cur_mix_ = params.wet_mix;
        cur_air_ = params.air_preserve;
        cur_bypass_fade_ = target_bypass;
        return;
    }

    // 1. Apply smoothed input gain and push raw dry audio to exact latency-matched delay line
    const float step_in = (params.input_gain_lin - cur_in_gain_) / static_cast<float>(count);
    for (int ch = 0; ch < num_channels_; ++ch) {
        const size_t c = static_cast<size_t>(ch);
        const float* src = in_channels[ch] + offset;
        float* gained = gain_in_buf_[c].data();

        dry_delay_fifo_[c].push(src, count);
        dry_delay_fifo_[c].pop(dry_delayed_buf_[c].data(), count);

        float gi = cur_in_gain_;
        for (int i = 0; i < count; ++i) {
            gi += step_in;
            gained[i] = src[i] * gi;
        }
    }

    // 2. Downsample host_sr -> model_sr and push into model_in_fifo_
    const int down_n = down_resampler_.processPlanar(
        ptr_in_const_.data(),
        count,
        ptr_resamp_in_mut_.data(),
        static_cast<int>(resampled_in_buf_[0].size()));

    for (int ch = 0; ch < num_channels_; ++ch) {
        const size_t c = static_cast<size_t>(ch);
        model_in_fifo_[c].push(resampled_in_buf_[c].data(), down_n);
    }

    // 3. Process as many full model chunks as are available
    const int chunk_samples = engine_.chunkSamples();
    while (model_in_fifo_[0].size() >= chunk_samples) {
        for (int ch = 0; ch < num_channels_; ++ch) {
            const size_t c = static_cast<size_t>(ch);
            model_in_fifo_[c].pop(model_chunk_in_[c].data(), chunk_samples);
        }

        engine_.processChunk(
            ptr_model_in_const_.data(),
            ptr_model_out_mut_.data(),
            params.max_reduction_db,
            params.smoothness,
            params.dereverb);

        const int up_n = up_resampler_.processPlanar(
            ptr_model_out_const_.data(),
            chunk_samples,
            ptr_resamp_out_mut_.data(),
            static_cast<int>(resampled_out_buf_[0].size()));

        for (int ch = 0; ch < num_channels_; ++ch) {
            const size_t c = static_cast<size_t>(ch);
            host_out_fifo_[c].push(resampled_out_buf_[c].data(), up_n);
        }
    }

    // 4. Pop exact `count` denoised samples, optionally preserve high-band vocal air (>7 kHz)
    //    modulated by the speech envelope, and blend with exact delay-compensated dry signal.
    const float step_out = (params.output_gain_lin - cur_out_gain_) / static_cast<float>(count);
    const float step_mix = (params.wet_mix - cur_mix_) / static_cast<float>(count);
    const float step_air = (params.air_preserve - cur_air_) / static_cast<float>(count);
    const float step_byp = (target_bypass - cur_bypass_fade_) / static_cast<float>(count);

    const float air_floor = (params.max_reduction_db >= 59.5f)
        ? 0.0f
        : std::pow(10.0f, -std::clamp(params.max_reduction_db, 0.0f, 60.0f) / 20.0f);

    for (int ch = 0; ch < num_channels_; ++ch) {
        const size_t c = static_cast<size_t>(ch);
        host_out_fifo_[c].pop(wet_out_buf_[c].data(), count);

        const float* wet = wet_out_buf_[c].data();
        const float* dry = dry_delayed_buf_[c].data();
        float* dst = out_channels[ch] + offset;

        float gi = cur_in_gain_;
        float go = cur_out_gain_;
        float mix = cur_mix_;
        float air = cur_air_;
        float bf = cur_bypass_fade_;

        float ed = env_dry_low_[c];
        float ew = env_wet_low_[c];
        float ag = air_gain_smooth_[c];
        auto& hpf1 = air_hpf_1_[c];
        auto& hpf2 = air_hpf_2_[c];

        for (int i = 0; i < count; ++i) {
            gi += step_in;
            go += step_out;
            mix += step_mix;
            air += step_air;
            bf += step_byp;

            const float dry_g = dry[i] * gi;
            float wet_full = wet[i];

            if (has_air_band_ && air > 1e-4f) {
                // Extract >7 kHz air band from phase-aligned dry signal
                const float air_sig = hpf2.tick(hpf1.tick(dry_g));
                // Track ratio of denoised energy to dry energy so vocal air opens on speech
                // and attenuates smoothly (down to air_floor) during pauses
                const float abs_d = std::abs(dry_g);
                const float abs_w = std::abs(wet[i]);
                ed = (abs_d > ed ? env_atk_coeff_ : env_rel_coeff_) * ed + (1.0f - (abs_d > ed ? env_atk_coeff_ : env_rel_coeff_)) * abs_d;
                ew = (abs_w > ew ? env_atk_coeff_ : env_rel_coeff_) * ew + (1.0f - (abs_w > ew ? env_atk_coeff_ : env_rel_coeff_)) * abs_w;
                const float target_air_g = std::clamp(ew / (ed + 1e-6f), air_floor, 1.0f);
                const float c_ag = (target_air_g > ag) ? env_atk_coeff_ : env_rel_coeff_;
                ag = c_ag * ag + (1.0f - c_ag) * target_air_g;
                wet_full += air_sig * ag * air;
            }

            const float blended = (wet_full * mix + dry_g * (1.0f - mix)) * go;
            dst[i] = blended * (1.0f - bf) + dry[i] * bf;
        }

        env_dry_low_[c] = ed;
        env_wet_low_[c] = ew;
        air_gain_smooth_[c] = ag;
    }

    cur_in_gain_ = params.input_gain_lin;
    cur_out_gain_ = params.output_gain_lin;
    cur_mix_ = params.wet_mix;
    cur_air_ = params.air_preserve;
    cur_bypass_fade_ = target_bypass;
}

} // namespace fast_dpdfnet
