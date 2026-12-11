# Fine-tuning recipe

The goal was to reduce noise and room sound without changing clean speech. We started from `models/dpdfnet_baseline_bt_fp32.onnx` and changed only the final mask convolution: 192 weights and one bias. The encoder, recurrent layers and deep filter stayed frozen.

1. **Make pairs.** From [Aynursusuz/noisy-speech-dataset](https://huggingface.co/datasets/Aynursusuz/noisy-speech-dataset/tree/448bde7c7d6306df102cee2a9f22a7dc07370fe0/data), select `clean_speech` and `noise_only` by filename. The `noisy` label alone also includes speech. Resample to 16 kHz, take three-second excerpts and append half a second for the tail.
2. **Simulate rooms.** Use 48 dry speech targets. Leave 12 inputs clean, add decaying random reflections to 12, and add reflections plus real background noise at 4–22 dB SNR to the other 24.
3. **Fit the mask.** Check the reconstructed spectrum against ONNX Runtime. Run up to 24 L-BFGS-B iterations on weighted complex spectral error, penalizing weight changes and giving clean examples extra weight. Limit each parameter change to ±0.06.
4. **Listen and measure.** Use 16 validation clips to choose the clean-speech weighting. Compare both models through the CLI on 16 different evaluation clips. Mean waveform SNR improved by about 0.1–0.2 dB; late-tail suppression did not consistently improve. The plugin’s De-reverb control is separate from this training.

## Reproduce

Build the CLI first. Download `train-00000-of-00011.parquet` and both `test-*.parquet` files from the pinned dataset link into `data/`. From the repository root, in a Python virtual environment:

```sh
python -m pip install numpy scipy soundfile pyarrow onnx onnxruntime
export OPENBLAS_NUM_THREADS=1
python scripts/tune_mask.py data
python scripts/tune_mask.py data --validation
python scripts/tune_mask.py data --evaluate
```

Training overwrites `models/dpdfnet_transparent_bt_fp32.onnx`, not the baseline. Rebuild the plugin to bundle the new weights.
