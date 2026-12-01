"""Regenerate every example SVG in examples/ with the exact CLI arguments used.

Run after exporting the models (python export_models.py):

    python make_examples.py            # all 8 examples
    python make_examples.py small      # only examples whose name starts with "small"

Each entry calls the real CLI entry point (model_graph_viewer.main), so this file
doubles as a list of copy-pasteable `python -m model_graph_viewer ...` commands and
cannot drift out of sync with the CLI flags. --profile prints the node/edge counts
and stage timings reported in the README benchmark table.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

from model_graph_viewer import main as cli_main

ROOT = Path(__file__).resolve().parent
SMALL = "models/small_split_shared/openvino_model.xml"
MOBILENET = "models/mobilenet_v2/openvino_model.xml"
TINYLLAMA = "models/tinyllama/openvino_model.xml"

# TinyLlama examples hide edge labels: with ~2,000-3,700 edges they only add clutter.
TINYLLAMA_HIGHLIGHTS = [
    "--highlight-exact", "__module.model.layers.0.self_attn.q_proj/ov_ext::linear/MatMul",
    "--highlight-exact",
    "__module.model.layers.0.self_attn/aten::scaled_dot_product_attention/ScaledDotProductAttention",
]  # fmt: skip

EXAMPLES: dict[str, list[str]] = {
    "small_raw": ["--model", SMALL],
    "small_transformed": [
        "--model", SMALL, "--passes", "hide-constants,highlight",
        "--highlight", "merge_add,matmul_left",
    ],
    "mobilenet_v2_raw": ["--model", MOBILENET],
    "mobilenet_v2_hide_constants": ["--model", MOBILENET, "--passes", "hide-constants"],
    "mobilenet_v2_simplified": [
        "--model", MOBILENET, "--passes", "fold-weight-converts,hide-constants,highlight",
        "--highlight-exact", "__module.features.3/aten::add/Add",
        "--highlight-exact", "__module.classifier.1/aten::linear/Add",
    ],
    "tinyllama_raw": ["--model", TINYLLAMA, "--hide-edge-tensors"],
    "tinyllama_hide_constants": [
        "--model", TINYLLAMA, "--passes", "hide-constants", "--hide-edge-tensors",
    ],
    "tinyllama_simplified": [
        "--model", TINYLLAMA, "--passes", "fold-weight-converts,hide-constants,highlight",
        *TINYLLAMA_HIGHLIGHTS, "--hide-edge-tensors",
    ],
}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Run each selected example through the CLI. Returns 1 if any model is missing or a run fails."""
    os.chdir(ROOT)  # model/output paths below are relative to the repository root
    prefixes = argv if argv is not None else sys.argv[1:]
    selected = {k: v for k, v in EXAMPLES.items() if not prefixes or k.startswith(tuple(prefixes))}
    failures = 0
    for name, args in selected.items():
        model_path = ROOT / args[args.index("--model") + 1]
        if not model_path.exists():
            print(f"[skip] {name}: {model_path} not found. Run 'python export_models.py' first.")
            failures += 1
            continue
        full_args = [*args, "--output", f"examples/{name}.svg", "--profile"]
        print(f"\n## {name}\n$ python -m model_graph_viewer {shlex.join(full_args)}")
        failures += cli_main(full_args) != 0
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
