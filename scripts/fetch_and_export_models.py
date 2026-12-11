#!/usr/bin/env python3
"""
Download upstream Ceva-IP/DPDFNet ONNX checkpoints from Hugging Face and export
optimized fast-dpdfnet models into ./models/ for bundling into FastDPDFNet.vst3.

Usage:
  # Install exporter dependencies (one-time, outside the C++ plugin build):
  pip install "fast-dpdfnet[convert] @ git+https://github.com/suyash-singh101/fast-dpdfnet.git"

  # Export flagship Seq-BT FP32 + 40ms QInt8 models into ./models/:
  python3 scripts/fetch_and_export_models.py --output-dir ./models

  # Or download drop-in upstream models without PyTorch/ONNX conversion:
  python3 scripts/fetch_and_export_models.py --download-only --models baseline dpdfnet2_48khz_hr
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

HF_ONNX_BASE = "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx"

UPSTREAM_FILES = {
    "baseline": "baseline.onnx",
    "dpdfnet2": "dpdfnet2.onnx",
    "dpdfnet4": "dpdfnet4.onnx",
    "dpdfnet8": "dpdfnet8.onnx",
    "dpdfnet2_8khz": "dpdfnet2_8khz.onnx",
    "dpdfnet8_8khz": "dpdfnet8_8khz.onnx",
    "dpdfnet2_48khz_hr": "dpdfnet2_48khz_hr.onnx",
    "dpdfnet8_48khz_hr": "dpdfnet8_48khz_hr.onnx",
}


def download_upstream(model_key: str, cache_dir: Path) -> Path:
    if model_key not in UPSTREAM_FILES:
        raise ValueError(f"Unknown model {model_key!r}. Choose from: {', '.join(sorted(UPSTREAM_FILES))}")
    filename = UPSTREAM_FILES[model_key]
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / filename
    if dest.is_file() and dest.stat().st_size > 100_000:
        print(f"[cached] {dest}")
        return dest

    url = f"{HF_ONNX_BASE}/{filename}"
    print(f"[download] {url} -> {dest}")
    tmp = dest.with_suffix(".onnx.part")
    req = urllib.request.Request(url, headers={"User-Agent": "FastDPDFNetVST3/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)
    return dest


def _normalize_baseline_for_fast_dpdfnet(src_onnx: Path, cache_dir: Path) -> Path:
    """
    Upstream Ceva-IP/DPDFNet occasionally re-exports baseline.onnx with shifted auto-generated
    `onnx::Conv_XXXX` initializer names while keeping the exact same named Conv nodes and weights.
    Map those Conv inputs by stable node name so fast_dpdfnet.export_batched_baseline() works
    across both old and new Hugging Face exports.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(src_onnx))
    init_names = {i.name for i in m.graph.initializer}
    if "onnx::Conv_1436" in init_names and "model.enc.df_fc_emb.0.layers.0.weight" in init_names:
        return src_onnx

    node_to_expected = {
        "/model/enc/erb_conv0/erb_conv0.1/Conv": ("onnx::Conv_1436", "onnx::Conv_1437"),
        "/model/enc/erb_conv1/erb_conv1.1/Conv": ("onnx::Conv_1439", "onnx::Conv_1440"),
        "/model/enc/erb_conv2/erb_conv2.1/Conv": ("onnx::Conv_1442", "onnx::Conv_1443"),
        "/model/enc/erb_conv3/erb_conv3.1/Conv": ("onnx::Conv_1445", "onnx::Conv_1446"),
        "/model/enc/df_conv0/df_conv0.2/Conv": ("onnx::Conv_1448", "onnx::Conv_1449"),
        "/model/enc/df_conv1/df_conv1.1/Conv": ("onnx::Conv_1451", "onnx::Conv_1452"),
        "/model/erb_dec/conv3p/conv3p.0/Conv": ("onnx::Conv_1454", "onnx::Conv_1455"),
        "/model/erb_dec/convt3/convt3.1/Conv": ("onnx::Conv_1457", "onnx::Conv_1458"),
        "/model/erb_dec/conv2p/conv2p.0/Conv": ("onnx::Conv_1460", "onnx::Conv_1461"),
        "/model/erb_dec/convt2/convt2.1/Conv": ("onnx::Conv_1463", "onnx::Conv_1464"),
        "/model/erb_dec/conv1p/conv1p.0/Conv": ("onnx::Conv_1466", "onnx::Conv_1467"),
        "/model/erb_dec/convt1/convt1.1/Conv": ("onnx::Conv_1469", "onnx::Conv_1470"),
        "/model/erb_dec/conv0p/conv0p.0/Conv": ("onnx::Conv_1472", "onnx::Conv_1473"),
        "/model/erb_dec/conv0_out/conv0_out.0/Conv": ("onnx::Conv_1475", "onnx::Conv_1476"),
        "/model/df_dec/df_convp/df_convp.2/Conv": ("onnx::Conv_1478", "onnx::Conv_1479"),
    }

    rename_map: dict[str, str] = {}
    for n in m.graph.node:
        if n.name in node_to_expected and len(n.input) >= 3:
            w_dst, b_dst = node_to_expected[n.name]
            rename_map[n.input[1]] = w_dst
            rename_map[n.input[2]] = b_dst

    for init in m.graph.initializer:
        if init.name in rename_map:
            init.name = rename_map[init.name]
    for n in m.graph.node:
        for idx, inp in enumerate(n.input):
            if inp in rename_map:
                n.input[idx] = rename_map[inp]

    # Unpack pre-stacked GroupedLinear weights [G, Cin, Cout] + bias [G*Cout]
    # into per-group layers.{g}.weight [Cout, Cin] + layers.{g}.bias [Cout]
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    gl_prefixes = [
        ("model.enc.df_fc_emb.0", 32),
        ("model.enc.emb_gru.linear_in.0", 16),
        ("model.enc.emb_gru.linear_out.0", 16),
        ("model.erb_dec.emb_gru.linear_in.0", 16),
        ("model.erb_dec.emb_gru.linear_out.0", 16),
        ("model.df_dec.df_gru.linear_in.0", 8),
        ("model.df_dec.df_skip", 16),
        ("model.df_dec.df_out.0", 16),
    ]
    for prefix, G in gl_prefixes:
        if f"{prefix}.layers.0.weight" in inits:
            continue
        w_key = f"{prefix}.weight"
        b_key = f"{prefix}.bias"
        if w_key in inits:
            w = inits[w_key]  # [G, Cin, Cout]
            c_out = w.shape[2]
            b = inits[b_key] if b_key in inits else np.zeros((G * c_out,), dtype=np.float32)
            for g in range(G):
                wg = np.ascontiguousarray(w[g].T, dtype=np.float32)  # [Cout, Cin]
                bg = np.ascontiguousarray(b[g * c_out : (g + 1) * c_out], dtype=np.float32)
                m.graph.initializer.append(numpy_helper.from_array(wg, f"{prefix}.layers.{g}.weight"))
                m.graph.initializer.append(numpy_helper.from_array(bg, f"{prefix}.layers.{g}.bias"))

    norm_path = cache_dir / "baseline_normalized.onnx"
    onnx.save(m, str(norm_path))
    return norm_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & export fast-dpdfnet ONNX models for FastDPDFNet.vst3")
    parser.add_argument("--output-dir", default="./models", help="Directory where plugin .onnx models will be saved")
    parser.add_argument("--cache-dir", default="./models/.cache", help="Cache directory for upstream HuggingFace downloads")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["baseline"],
        choices=sorted(UPSTREAM_FILES.keys()),
        help="Upstream model(s) to fetch/optimize (default: baseline)",
    )
    parser.add_argument("--chunk-frames", type=int, default=4, help="Fixed chunk frames T for Seq-BT QInt8 (4=40ms, 10=100ms)")
    parser.add_argument("--download-only", action="store_true", help="Only download upstream T=1 .onnx files without fast-dpdfnet graph optimization")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for key in args.models:
        src = download_upstream(key, cache_dir)
        if args.download_only:
            dst = out_dir / src.name
            shutil.copy2(src, dst)
            print(f"[copied] {dst} ({dst.stat().st_size / 1048576:.2f} MB)")
            continue

        try:
            from fast_dpdfnet import export_batched_baseline, optimize_t1_onnx
        except ImportError as exc:
            raise SystemExit(
                "fast-dpdfnet[convert] is required for graph optimization.\n"
                "Install with:\n"
                '  pip install "fast-dpdfnet[convert] @ git+https://github.com/suyash-singh101/fast-dpdfnet.git"\n'
                "Or run with --download-only to use the upstream ONNX checkpoint directly."
            ) from exc

        if key == "baseline":
            norm_src = _normalize_baseline_for_fast_dpdfnet(src, cache_dir)
            p_bt = export_batched_baseline(norm_src, out_dir / "dpdfnet_baseline_bt_fp32.onnx", pad8_simd=True)
            print(f"[Seq-BT FP32]  {p_bt} ({p_bt.stat().st_size / 1048576:.2f} MB)")
            p_bt_q = export_batched_baseline(
                norm_src,
                out_dir / f"dpdfnet_baseline_bt_t{args.chunk_frames}_qint8.onnx",
                pad8_simd=True,
                fixed_t_qint8=args.chunk_frames,
            )
            print(f"[Seq-BT QInt8] {p_bt_q} ({p_bt_q.stat().st_size / 1048576:.2f} MB)")
        else:
            p_t1 = optimize_t1_onnx(src, out_dir / f"{key}_t1_fp32.onnx", quantize_qint8=False)
            print(f"[T=1 FP32]     {p_t1} ({p_t1.stat().st_size / 1048576:.2f} MB)")
            p_t1_q = optimize_t1_onnx(src, out_dir / f"{key}_t1_qint8.onnx", quantize_qint8=True)
            print(f"[T=1 QInt8]    {p_t1_q} ({p_t1_q.stat().st_size / 1048576:.2f} MB)")


if __name__ == "__main__":
    main()
