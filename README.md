# FastDPDFNet Denoiser

A real-time speech denoiser for Linux and Windows, available as a VST3 plugin and a WAV command-line tool. It uses DPDFNet to reduce background noise and an adjustable **De-reverb** control to soften late room reflections.

## Build and test

Install Git, CMake 3.24+ and a C++17 compiler. The first build downloads the VST3 SDK and ONNX Runtime. Four ONNX models are included; no Python or training is required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
cmake --build build --config Release --target zip
```

Extract the ZIP from `dist/` and copy the entire `FastDPDFNet.vst3` folder to `~/.vst3/` on Linux or `C:\Program Files\Common Files\VST3\` on Windows. Rescan plugins in your DAW.

## Use the tuned model

Select **dpdfnet transparent bt fp32** under **Model**. The baseline remains the default. Start with **Max Reduction** at 30 dB and **De-reverb** at 60%. Lower De-reverb if word endings sound too short.

For a WAV file on Linux:

```sh
./build/fast_dpdfnet_cli --model models/dpdfnet_transparent_bt_fp32.onnx \
  --in noisy.wav --out clean.wav
```

[Fine-tuning recipe](docs/fine-tuning.md) · [Apache 2.0 license](LICENSE) · [Credits and model sources](NOTICE.md)
