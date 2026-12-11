#include "engine/ort_loader.h"

#include <cstdlib>
#include <mutex>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fast_dpdfnet {

namespace {

void moduleAddressAnchor() {}

std::mutex& runtimeMutex() {
    static std::mutex m;
    return m;
}

std::string getEnvString(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        std::string res(buf);
        free(buf);
        return res;
    }
    return {};
#else
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string();
#endif
}

} // namespace

std::filesystem::path getCurrentModuleDirectory() {
#ifdef _WIN32
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&moduleAddressAnchor),
            &hm) != 0 && hm != nullptr) {
        std::vector<wchar_t> buf(MAX_PATH);
        for (;;) {
            DWORD len = GetModuleFileNameW(hm, buf.data(), static_cast<DWORD>(buf.size()));
            if (len == 0) {
                break;
            }
            if (len < buf.size()) {
                return std::filesystem::path(std::wstring(buf.data(), len)).parent_path();
            }
            buf.resize(buf.size() * 2);
        }
    }
    return std::filesystem::current_path();
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&moduleAddressAnchor), &info) != 0 && info.dli_fname != nullptr) {
        std::error_code ec;
        auto p = std::filesystem::weakly_canonical(std::filesystem::path(info.dli_fname), ec);
        if (!ec) {
            return p.parent_path();
        }
        return std::filesystem::path(info.dli_fname).parent_path();
    }
    return std::filesystem::current_path();
#endif
}

OrtRuntime& OrtRuntime::instance() {
    static OrtRuntime inst;
    return inst;
}

bool OrtRuntime::acquire(const OrtApi** api_out, OrtEnv** env_out, std::string* err_out) {
    std::lock_guard<std::mutex> lock(runtimeMutex());

    if (api_ == nullptr) {
        const auto mod_dir = getCurrentModuleDirectory();
        std::vector<std::filesystem::path> candidates;

        const std::string env_lib = getEnvString("FAST_DPDFNET_ORT_LIB");
        if (!env_lib.empty()) {
            candidates.emplace_back(env_lib);
        }

#ifdef _WIN32
        candidates.push_back(mod_dir / L"onnxruntime.dll");
        candidates.push_back(mod_dir.parent_path() / L"Resources" / L"onnxruntime.dll");
        candidates.emplace_back(L"onnxruntime.dll");
#else
        candidates.push_back(mod_dir / "libonnxruntime.so");
        candidates.push_back(mod_dir / "libonnxruntime.so.1");
        candidates.push_back(mod_dir / "libonnxruntime.so.1.21.0");
        candidates.push_back(mod_dir.parent_path() / "Resources" / "libonnxruntime.so");
        candidates.emplace_back("libonnxruntime.so.1");
        candidates.emplace_back("libonnxruntime.so");
        candidates.emplace_back("libonnxruntime.so.1.21");
#endif

        using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*)(void);
        GetApiBaseFn get_api_base = nullptr;

        std::string errors;
        for (const auto& cand : candidates) {
            if (cand.has_parent_path()) {
                std::error_code ec;
                if (!std::filesystem::exists(cand, ec)) {
                    continue;
                }
            }

#ifdef _WIN32
            HMODULE h = LoadLibraryExW(cand.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (!h) {
                h = LoadLibraryW(cand.c_str());
            }
            if (h) {
                auto fn = reinterpret_cast<GetApiBaseFn>(GetProcAddress(h, "OrtGetApiBase"));
                if (fn) {
                    lib_handle_ = reinterpret_cast<void*>(h);
                    get_api_base = fn;
                    loaded_path_ = cand.string();
                    break;
                }
                FreeLibrary(h);
            }
#else
            void* h = dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
            if (h) {
                auto fn = reinterpret_cast<GetApiBaseFn>(dlsym(h, "OrtGetApiBase"));
                if (fn) {
                    lib_handle_ = h;
                    get_api_base = fn;
                    loaded_path_ = cand.string();
                    break;
                }
                dlclose(h);
            } else {
                const char* dlerr = dlerror();
                if (dlerr) {
                    errors += cand.string() + ": " + dlerr + "; ";
                }
            }
#endif
        }

        if (!get_api_base) {
            last_error_ = "Failed to dynamically load ONNX Runtime library. " + errors;
            if (err_out) *err_out = last_error_;
            return false;
        }

        const OrtApiBase* base = get_api_base();
        if (!base) {
            last_error_ = "OrtGetApiBase() returned null";
            if (err_out) *err_out = last_error_;
            return false;
        }

        const OrtApi* api = nullptr;
        for (uint32_t ver = ORT_API_VERSION; ver >= 17; --ver) {
            api = base->GetApi(ver);
            if (api != nullptr) {
                break;
            }
        }
        if (!api) {
            last_error_ = "ONNX Runtime GetApi() failed for supported API versions";
            if (err_out) *err_out = last_error_;
            return false;
        }
        api_ = api;
    }

    if (env_ == nullptr) {
        OrtEnv* env = nullptr;
        OrtStatus* status = api_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "FastDPDFNetVST3", &env);
        if (status != nullptr) {
            last_error_ = std::string("OrtCreateEnv failed: ") + api_->GetErrorMessage(status);
            api_->ReleaseStatus(status);
            if (err_out) *err_out = last_error_;
            return false;
        }
        env_ = env;
    }

    ++ref_count_;
    if (api_out) *api_out = api_;
    if (env_out) *env_out = env_;
    return true;
}

void OrtRuntime::release() {
    std::lock_guard<std::mutex> lock(runtimeMutex());
    if (ref_count_ > 0) {
        --ref_count_;
    }
    if (ref_count_ == 0 && env_ != nullptr && api_ != nullptr) {
        api_->ReleaseEnv(env_);
        env_ = nullptr;
    }
}

} // namespace fast_dpdfnet
