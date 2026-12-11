#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace fast_dpdfnet {

struct DiscoveredModel {
    std::string display_name;
    std::filesystem::path path;
};

// Discover available .onnx models in bundle Resources/models/, plugin dir,
// $FAST_DPDFNET_MODEL_DIR, and standard user config directories.
std::vector<DiscoveredModel> discoverAvailableModels();

} // namespace fast_dpdfnet
