#pragma once

#include "pluginterfaces/base/fplatform.h"

#define MAJOR_VERSION_STR "1"
#define MAJOR_VERSION_INT 1

#define SUB_VERSION_STR "0"
#define SUB_VERSION_INT 0

#define RELEASE_NUMBER_STR "0"
#define RELEASE_NUMBER_INT 0

#define BUILD_NUMBER_STR "1"
#define BUILD_NUMBER_INT 1

#define FULL_VERSION_STR MAJOR_VERSION_STR "." SUB_VERSION_STR "." RELEASE_NUMBER_STR "." BUILD_NUMBER_STR
#define VERSION_STR MAJOR_VERSION_STR "." SUB_VERSION_STR "." RELEASE_NUMBER_STR

#define stringPluginName "FastDPDFNet Denoiser"
#define stringOriginalFilename "FastDPDFNet.vst3"
#if SMTG_PLATFORM_64
#define stringFileDescription "FastDPDFNet Noise Reduction VST3 Plugin (64Bit)"
#else
#define stringFileDescription "FastDPDFNet Noise Reduction VST3 Plugin"
#endif
#define stringCompanyName "FastDPDFNet"
#define stringCompanyWeb "https://github.com/D35P4C1T0/denoiser"
#define stringCompanyEmail ""
#define stringLegalCopyright "Apache-2.0 License"
#define stringLegalTrademarks "VST is a trademark of Steinberg Media Technologies GmbH"
