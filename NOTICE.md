# Credits and modifications

This independent plugin is not an official Ceva or Steinberg product.

- [DPDFNet](https://github.com/ceva-ip/DPDFNet) and [pretrained models](https://huggingface.co/Ceva-IP/DPDFNet): Ceva, Inc., Apache-2.0.
- [fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet): Suyash Singh, Apache-2.0. The distributed models use optimized streaming graphs, including batched FP32 and quantized variants. See the [upstream modifications](https://github.com/suyash-singh101/fast-dpdfnet/blob/main/MODIFICATIONS.md).
- `dpdfnet_transparent_bt_fp32.onnx` additionally modifies the baseline mask convolution using a subset of [Aynursusuz/noisy-speech-dataset](https://huggingface.co/datasets/Aynursusuz/noisy-speech-dataset), derived from [haydarkadioglu/speech-noise-dataset](https://huggingface.co/datasets/haydarkadioglu/speech-noise-dataset). The subset is not redistributed.
- [VST3 SDK](https://github.com/steinbergmedia/vst3sdk): Steinberg Media Technologies GmbH, MIT. VST is a trademark of Steinberg Media Technologies GmbH.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): Microsoft Corporation, MIT. Runtime and SDK notices are included in the plugin bundle under `Contents/Resources/licenses/`.
