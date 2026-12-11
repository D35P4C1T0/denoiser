#include "engine/model_discovery.h"
#include "engine/ort_loader.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <set>

namespace fast_dpdfnet {

namespace {

std::string getEnvStr(const char* name) {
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

std::string toLower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

int modelPriority(const std::string& filename_lower) {
    // Prefer flagship fast-dpdfnet Seq-BT models first, then drop-in optimized T=1, then 48kHz / others
    if (filename_lower.find("bt_fp32") != std::string::npos) return 0;
    if (filename_lower.find("bt_") != std::string::npos && filename_lower.find("qint8") != std::string::npos) return 1;
    if (filename_lower.find("bt") != std::string::npos) return 2;
    if (filename_lower.find("48khz") != std::string::npos && filename_lower.find("t1") != std::string::npos) return 3;
    if (filename_lower.find("t1_fp32") != std::string::npos) return 4;
    if (filename_lower.find("t1_qint8") != std::string::npos) return 5;
    if (filename_lower.find("48khz") != std::string::npos) return 6;
    if (filename_lower.find("baseline") != std::string::npos) return 7;
    return 10;
}

std::string makeDisplayName(const std::filesystem::path& p) {
    std::string stem = p.stem().string();
    // Clean human-friendly display name
    for (char& c : stem) {
        if (c == '_') c = ' ';
    }
    return stem;
}

} // namespace

std::vector<DiscoveredModel> discoverAvailableModels() {
    const auto mod_dir = getCurrentModuleDirectory();

    std::vector<std::filesystem::path> search_dirs;
    // 1. Inside .vst3 bundle: Contents/Resources/models/
    search_dirs.push_back(mod_dir.parent_path() / "Resources" / "models");
    // 2. Next to plugin / CLI executable
    search_dirs.push_back(mod_dir / "models");
    search_dirs.push_back(mod_dir);
    // 3. Explicit environment override
    const std::string env_dir = getEnvStr("FAST_DPDFNET_MODEL_DIR");
    if (!env_dir.empty()) {
        search_dirs.emplace_back(env_dir);
    }
    // 4. User data directories
#ifdef _WIN32
    const std::string appdata = getEnvStr("APPDATA");
    if (!appdata.empty()) {
        search_dirs.push_back(std::filesystem::path(appdata) / "FastDPDFNet" / "models");
    }
    const std::string local_appdata = getEnvStr("LOCALAPPDATA");
    if (!local_appdata.empty()) {
        search_dirs.push_back(std::filesystem::path(local_appdata) / "FastDPDFNet" / "models");
    }
    const std::string userprofile = getEnvStr("USERPROFILE");
    if (!userprofile.empty()) {
        search_dirs.push_back(std::filesystem::path(userprofile) / ".cache" / "fast-dpdfnet");
    }
#else
    const std::string xdg_data = getEnvStr("XDG_DATA_HOME");
    const std::string home = getEnvStr("HOME");
    if (!xdg_data.empty()) {
        search_dirs.push_back(std::filesystem::path(xdg_data) / "FastDPDFNet" / "models");
    } else if (!home.empty()) {
        search_dirs.push_back(std::filesystem::path(home) / ".local" / "share" / "FastDPDFNet" / "models");
    }
    if (!home.empty()) {
        search_dirs.push_back(std::filesystem::path(home) / ".cache" / "fast-dpdfnet");
    }
#endif

    std::vector<DiscoveredModel> found;
    std::set<std::string> seen_filenames;

    for (const auto& dir : search_dirs) {
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) {
            continue;
        }
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            const auto& p = entry.path();
            if (toLower(p.extension().string()) != ".onnx") continue;

            const std::string fname_lower = toLower(p.filename().string());
            if (seen_filenames.count(fname_lower)) continue;
            seen_filenames.insert(fname_lower);

            found.push_back(DiscoveredModel{makeDisplayName(p), p});
        }
    }

    std::stable_sort(found.begin(), found.end(), [](const DiscoveredModel& a, const DiscoveredModel& b) {
        const std::string fa = toLower(a.path.filename().string());
        const std::string fb = toLower(b.path.filename().string());
        const int pa = modelPriority(fa);
        const int pb = modelPriority(fb);
        if (pa != pb) return pa < pb;
        return fa < fb;
    });

    return found;
}

} // namespace fast_dpdfnet
