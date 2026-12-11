#pragma once

#include <onnxruntime_c_api.h>

#include <filesystem>
#include <string>

namespace fast_dpdfnet {

// Returns the directory containing the currently executing plugin (.vst3 / .so / .dll) or executable.
std::filesystem::path getCurrentModuleDirectory();

// Dynamic loader & ref-counted OrtEnv manager for ONNX Runtime C API.
// Loads onnxruntime.dll (Windows) or libonnxruntime.so (Linux) from the plugin bundle directory
// first, falling back to $FAST_DPDFNET_ORT_LIB and system library search paths.
// Ref-counting OrtEnv guarantees OrtEnv is released while the last DPDFNetEngine is destroyed
// (before process exit / dlclose static teardown), preventing LIFO teardown crashes with dlopen.
class OrtRuntime {
public:
    static OrtRuntime& instance();

    // Acquire a reference to the shared OrtApi + OrtEnv. Must be balanced with release().
    bool acquire(const OrtApi** api_out, OrtEnv** env_out, std::string* err_out = nullptr);
    void release();

    std::string loadedLibraryPath() const { return loaded_path_; }

private:
    OrtRuntime() = default;
    ~OrtRuntime() = default;

    OrtRuntime(const OrtRuntime&) = delete;
    OrtRuntime& operator=(const OrtRuntime&) = delete;

    void* lib_handle_ = nullptr;
    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    int ref_count_ = 0;
    std::string loaded_path_;
    std::string last_error_;
};

} // namespace fast_dpdfnet
