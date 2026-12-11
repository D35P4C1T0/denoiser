#include "public.sdk/source/main/pluginfactory.h"
#include "vst3/controller.h"
#include "vst3/plugin_ids.h"
#include "vst3/processor.h"
#include "vst3/version.h"

BEGIN_FACTORY_DEF(stringCompanyName, stringCompanyWeb, stringCompanyEmail)

    DEF_CLASS2(
        INLINE_UID_FROM_FUID(fast_dpdfnet::vst3::kProcessorUID),
        PClassInfo::kManyInstances,
        kVstAudioEffectClass,
        stringPluginName,
        Steinberg::Vst::kDistributable,
        Steinberg::Vst::PlugType::kFxRestoration,
        FULL_VERSION_STR,
        kVstVersionString,
        fast_dpdfnet::vst3::FastDPDFNetProcessor::createInstance)

    DEF_CLASS2(
        INLINE_UID_FROM_FUID(fast_dpdfnet::vst3::kControllerUID),
        PClassInfo::kManyInstances,
        kVstComponentControllerClass,
        stringPluginName " Controller",
        0,
        "",
        FULL_VERSION_STR,
        kVstVersionString,
        fast_dpdfnet::vst3::FastDPDFNetController::createInstance)

END_FACTORY
