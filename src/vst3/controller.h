#pragma once

#include "engine/model_discovery.h"
#include "vst3/plugin_ids.h"

#include "public.sdk/source/vst/vsteditcontroller.h"

#include <vector>

namespace fast_dpdfnet::vst3 {

class FastDPDFNetController : public Steinberg::Vst::EditController {
public:
    FastDPDFNetController() = default;
    ~FastDPDFNetController() override = default;

    static Steinberg::FUnknown* createInstance(void*) {
        return static_cast<Steinberg::Vst::IEditController*>(new FastDPDFNetController());
    }

    Steinberg::tresult PLUGIN_API initialize(Steinberg::FUnknown* context) override;
    Steinberg::tresult PLUGIN_API setComponentState(Steinberg::IBStream* state) override;
    Steinberg::tresult PLUGIN_API notify(Steinberg::Vst::IMessage* message) override;

private:
    std::vector<DiscoveredModel> models_;
};

} // namespace fast_dpdfnet::vst3
