#!/usr/bin/env python3
"""
Helper script to create / export the 3 OpenVINO IR models used for examples and benchmarks.

Why a script instead of committing model files?
    OpenVINO IR splits a model into:
      - openvino_model.xml : lightweight graph blueprint (ops, edges, shapes)
      - openvino_model.bin : raw weight numbers (can be >2 GB for TinyLlama-1.1B!)
    Per the assignment instructions, large weight files should NOT be committed to Git.
    Running this script reproduces all three models locally inside ./models/:

      1. small_split_shared : Small synthetic OpenVINO model exercising dynamic shapes,
                              multi-output Split, and a shared Constant weight.
      2. mobilenet_v2       : Real medium-sized CNN (MobileNetV2 from torchvision)
                              converted to OpenVINO IR.
      3. tinyllama          : Real 1.1B LLM (TinyLlama/TinyLlama-1.1B-Chat-v1.0)
                              exported to fp16 OpenVINO IR via optimum-cli.

Usage:
    python export_models.py                        # all three models (default)
    python export_models.py --models small mobilenet
    python export_models.py --models tinyllama
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def export_small_model(out_dir: Path) -> Path:
    """Build and save a tiny 10-op model: dynamic batch size, a 2-output Split, and one shared weight."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "openvino_model.xml"

    # Dynamic batch dimension [?, 16] tests dynamic tensor shape handling.
    param = ops.parameter(ov.PartialShape([ov.Dimension.dynamic(), 16]), np.float32, name="input_x")
    split_axis = ops.constant(np.int64(1), name="split_axis")
    # Split produces TWO outputs (out 0 and out 1) of shape [?, 8].
    split = ops.split(param, split_axis, num_splits=2, name="split_features")

    # One shared weight Constant plugged into BOTH MatMul branches (port 1 on each).
    shared_weight = ops.constant(np.ones((8, 8), dtype=np.float32), name="shared_weight")
    bias = ops.constant(np.zeros((1, 8), dtype=np.float32), name="output_bias")

    mm_left = ops.matmul(split.output(0), shared_weight, False, False, name="matmul_left")
    mm_right = ops.matmul(split.output(1), shared_weight, False, False, name="matmul_right")

    merged = ops.add(mm_left, mm_right, name="merge_add")
    biased = ops.add(merged, bias, name="add_bias")
    result = ops.result(biased, name="output_y")

    model = ov.Model([result], [param], "small_split_shared")
    # Keep weights in fp32 so shared_weight connects directly to both MatMuls.
    ov.save_model(model, str(xml_path), compress_to_fp16=False)
    print(f"[small] Saved OpenVINO IR to {xml_path}")
    return xml_path


def export_mobilenet_v2(out_dir: Path) -> Path:
    """Convert PyTorch's MobileNetV2 to fp16 OpenVINO IR. Random weights are fine: we only draw the graph."""
    import openvino as ov
    import torch
    from torchvision.models import mobilenet_v2

    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "openvino_model.xml"

    pt_model = mobilenet_v2(weights=None)
    pt_model.eval()
    example_input = torch.randn(1, 3, 224, 224)

    ov_model = ov.convert_model(pt_model, example_input=example_input)
    # Save with fp16 compression (default OpenVINO deployment format) so the graph
    # also demonstrates Constant -> Convert decompression patterns.
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=True)
    print(f"[mobilenet] Saved OpenVINO IR to {xml_path}")
    return xml_path


def export_tinyllama(out_dir: Path) -> Path:
    """Export TinyLlama-1.1B-Chat-v1.0 to fp16 OpenVINO IR with optimum-cli (skipped if already exported)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "openvino_model.xml"
    if xml_path.exists():
        print(f"[tinyllama] Already exported at {xml_path}")
        return xml_path

    # Uses the exact optimum-cli command recommended in Section 1 of the assignment.
    cmd = [
        "optimum-cli",
        "export",
        "openvino",
        "--model",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "--weight-format",
        "fp16",
        str(out_dir),
    ]
    print(f"[tinyllama] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[tinyllama] Saved OpenVINO IR to {xml_path}")
    return xml_path


def main(argv: list[str] | None = None) -> int:
    """Export the models named in --models (all three by default)."""
    parser = argparse.ArgumentParser(description="Export example OpenVINO models locally.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["small", "mobilenet", "tinyllama"],
        default=["small", "mobilenet", "tinyllama"],
        help="Which models to export (default: all three).",
    )
    args = parser.parse_args(argv)

    if "small" in args.models:
        export_small_model(MODELS_DIR / "small_split_shared")
    if "mobilenet" in args.models:
        export_mobilenet_v2(MODELS_DIR / "mobilenet_v2")
    if "tinyllama" in args.models:
        export_tinyllama(MODELS_DIR / "tinyllama")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
