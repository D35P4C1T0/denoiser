"""Fit the final mask convolution of the bundled dynamic FP32 model."""

import argparse
import base64
import io
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as parquet
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from onnx import numpy_helper
from scipy import signal
from scipy.optimize import minimize
from scipy.special import expit


BASE = Path('models/dpdfnet_baseline_bt_fp32.onnx')
TUNED = Path('models/dpdfnet_transparent_bt_fp32.onnx')
RATE = 16000
WINDOW = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(320) + 0.5) / 320) ** 2)


def examples(path, count, seed):
    rng = np.random.default_rng(seed)
    groups = {'clean_speech': [], 'noise_only': []}
    for batch in parquet.ParquetFile(path).iter_batches(8):
        for row in batch.to_pylist():
            group = row['filename'].replace('\\', '/').split('/')[0]
            if group not in groups or len(groups[group]) >= count:
                continue
            audio, rate = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32')
            samples = signal.resample_poly(audio, RATE, rate)
            length = 3 * RATE
            chunks = samples[:len(samples) // length * length].reshape(-1, length)
            rms = np.sqrt(np.mean(chunks ** 2, axis=1))
            if rms.max() < 1e-5:
                continue
            selected = rng.choice(np.flatnonzero(rms > 0.5 * rms.max()))
            groups[group].append(chunks[selected] / rms[selected])
        if min(map(len, groups.values())) == count:
            break
    if min(map(len, groups.values())) < count:
        raise ValueError('Not enough distinct speech or noise clips in this shard')
    for voice, noise in zip(groups['clean_speech'], groups['noise_only']):
        clean = np.pad(voice, (0, 8000))
        impulse = rng.normal(size=8000) * np.exp(-6.91 * np.arange(8000) / (RATE * rng.uniform(.3, .85)))
        impulse[:rng.integers(180, 500)] = 0
        impulse *= rng.uniform(.25, .65) / np.linalg.norm(impulse)
        room = clean + signal.fftconvolve(clean, impulse)[:len(clean)]
        background = np.resize(noise, len(clean)) * 10 ** (-rng.uniform(4, 22) / 20)
        scale = .8 / max(np.abs(clean).max(), np.abs(room + background).max())
        yield tuple((audio * scale).astype('f') for audio in (clean, room, room + background))


def spectrum(audio):
    frames = sliding_window_view(np.pad(audio, (160, 640)), 320)[::160]
    return (np.fft.rfft(frames * WINDOW) / 320).astype('complex64')


def features(session, metadata, spec):
    def normalize(values, key):
        initial = np.fromstring(metadata[key], sep=',')
        return signal.lfilter([.02], [1, -.98], values, axis=0, zi=.98 * initial[None])[0]

    bank = np.frombuffer(base64.b64decode(metadata['erb_fb_f32_b64']), '<f4').reshape(161, 32)
    levels = 10 * np.log10(np.abs(spec) ** 2 @ bank + 1e-10)
    erb = (levels - normalize(levels, 'erb_norm_init')) * .025
    low = spec[:, :96]
    normalized = low / np.sqrt(normalize(np.abs(low), 'spec_norm_init') + 1e-12)
    inputs = dict(erb_feat=erb[None, None].astype('f'),
                  spec_feat=np.stack([normalized.real, normalized.imag])[None].astype('f'),
                  spec_scaled=spec.view('f').reshape(1, len(spec), 161, 2))
    for state in session.get_inputs()[3:]:
        inputs[state.name] = np.zeros([dim if isinstance(dim, int) else 1 for dim in state.shape], 'f')
    hidden, coefficients, output = session.run(['/Add_4_output_0', '/Slice_6_output_0', 'spec_e'], inputs)
    patches = sliding_window_view(np.pad(hidden[0], ((0, 0), (0, 0), (1, 1))), 3, axis=2)
    design = patches.transpose(1, 2, 0, 3).reshape(-1, 192)
    return design, coefficients.view('complex64')[0, ..., 0], output.view('complex64')[0, ..., 0] / 320


def fit(pairs):
    model = onnx.load(BASE)
    params = {item.name: item for item in model.graph.initializer}
    kernel, bias = params['conv0_out.weight'], params['conv0_out.bias']
    original = np.r_[numpy_helper.to_array(kernel).ravel(), numpy_helper.to_array(bias)]
    inverse = numpy_helper.to_array(params['erb_inv_fb'])
    metadata = {item.key: item.value for item in model.metadata_props}
    for name in ['/Add_4_output_0', '/Slice_6_output_0']:
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options)
    del model.graph.output[-2:]
    data = []
    for idx, pair in enumerate(pairs):
        spec = spectrum(pair[(2, 0, 2, 1)[idx % 4]])
        design, coefficients, reference = features(session, metadata, spec)
        data.append((design, coefficients, reference, np.roll(spec, 2, axis=0), spectrum(pair[0])))
    design, coefficients, reference, delayed, clean = map(np.stack, zip(*data))
    del data
    delayed[:, :2] = 0
    target = clean[:, :-4]
    weights = 1 / (.003 + np.abs(target))
    weights[1::4] = 60 / (.009 + np.abs(target[1::4]))
    penalty = .4 * len(design)

    def objective(delta):
        current = original + delta.astype('f')
        mask = expit(design @ current[:-1] + current[-1]).reshape(len(design), -1, 32)
        masked = delayed * (mask @ inverse)
        output = masked[:, 2:-2].copy()
        taps = sliding_window_view(masked[:, :, :96], 5, axis=1)
        output[:, :, :96] = (taps * coefficients[:, 4:]).sum(axis=-1)
        if not delta.any():
            np.testing.assert_allclose(output, reference[:, 4:], atol=2e-6)
        error = output - target
        loss = np.sum(weights * np.abs(error) ** 2, dtype='d')
        grad = 2 * weights * error
        adjoint = np.zeros_like(masked)
        adjoint[:, 2:-2, 96:] = grad[:, :, 96:]
        for tap in range(5):
            adjoint[:, tap:tap + grad.shape[1], :96] += grad[:, :, :96] * coefficients[:, 4:, :, tap].conj()
        slope = (adjoint * delayed.conj()).real @ inverse.T * mask * (1 - mask)
        gradient = np.einsum('bnd,bn->d', design, slope.reshape(len(design), -1))
        return loss + penalty * (delta @ delta), np.r_[gradient, slope.sum()] + 2 * penalty * delta

    result = minimize(objective, np.zeros(original.size), jac=True, method='L-BFGS-B',
                      bounds=[(-.06, .06)] * original.size, options={'maxiter': 24})
    print(result.message, 'loss:', result.fun)
    if not np.isfinite(result.fun) or result.fun >= objective(np.zeros(original.size))[0]:
        raise RuntimeError('No loss improvement')
    tuned = original + result.x.astype('f')
    kernel.CopyFrom(numpy_helper.from_array(tuned[:-1].reshape(kernel.dims), kernel.name))
    bias.CopyFrom(numpy_helper.from_array(tuned[-1:], bias.name))
    onnx.checker.check_model(model)
    onnx.save(model, TUNED)


def evaluate(pairs, cli):
    with tempfile.TemporaryDirectory() as folder:
        source, dest = Path(folder) / 'in.wav', Path(folder) / 'out.wav'
        for kind, clips in zip(('clean', 'room', 'room+noise'), zip(*pairs)):
            for model in (BASE, TUNED):
                scores = []
                for (clean, *_), clip in zip(pairs, clips):
                    sf.write(source, clip, RATE, subtype='FLOAT')
                    subprocess.run([cli, '--model', model, '--in', source, '--out', dest],
                                   stdout=subprocess.DEVNULL, check=True)
                    out, _ = sf.read(dest)
                    power = np.sum(clean ** 2)
                    scores.append(10 * np.log10([power / np.sum((clean - out) ** 2),
                                                 np.sum(out ** 2) / power,
                                                 (np.sum(out[-7500:] ** 2) + 1e-12) / power]))
                print(kind, model.stem, 'mean SNR, level change, tail/voice (dB):', np.mean(scores, axis=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shards', type=Path)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--cli', default='build/fast_dpdfnet_cli')
    args = parser.parse_args()
    if args.validation:
        evaluate(list(examples(args.shards / 'test-00000-of-00002.parquet', 16, 422)), args.cli)
    elif args.evaluate:
        evaluate(list(examples(args.shards / 'test-00001-of-00002.parquet', 16, 423)), args.cli)
    else:
        fit(examples(args.shards / 'train-00000-of-00011.parquet', 48, 421))
