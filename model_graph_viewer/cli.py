"""The command-line interface: `python -m model_graph_viewer --model ... --output ...`.

It turns the command-line flags into pass objects and then calls visualize_model().
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from .api import visualize_model
from .exceptions import PassConfigurationError, VisualizerError
from .passes import TransformationPass, build_pass, list_registered_passes
from .renderer import GraphvizRenderer


def _parse_csv_values(items: Sequence[str] | None) -> list[str]:
    """Turn ['a,b', 'c'] into ['a', 'b', 'c'], dropping spaces and empty parts."""
    if not items:
        return []
    result: list[str] = []
    for item in items:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                result.append(cleaned)
    return result


def _parse_option_value(raw: str) -> Any:
    """Turn the text after '=' into a Python value.

    Tried in order: JSON ('4' -> 4, 'false' -> False, '["a"]' -> ['a']),
    then a comma list ('a,b' -> ['a', 'b']), otherwise the plain string.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    if "," in raw:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return raw


def _parse_pass_options(items: Sequence[str] | None) -> dict[str, dict[str, Any]]:
    """Group '--pass-option PASS.OPTION=VALUE' flags into {pass: {option: value}}.

    Example: 'highlight.border_width=4' -> {'highlight': {'border_width': 4}}.
    """
    options: dict[str, dict[str, Any]] = {}
    for item in items or ():
        # partition() splits at the first '=' (and then the first '.') only.
        target, has_equals, raw_value = item.partition("=")
        pass_name, has_dot, option = target.strip().partition(".")
        if not has_equals or not has_dot or not pass_name or not option:
            raise PassConfigurationError(
                f"Invalid --pass-option {item!r}. Expected PASS.OPTION=VALUE, "
                "e.g. 'hide-constants.skip_consumer_op_types=Result'."
            )
        options.setdefault(pass_name.lower(), {})[option] = _parse_option_value(raw_value.strip())
    return options


def build_arg_parser() -> argparse.ArgumentParser:
    """Define every command-line flag."""
    parser = argparse.ArgumentParser(
        prog="python -m model_graph_viewer",
        description=(
            "Visualize neural network models (OpenVINO IR) as SVG graphs "
            "with configurable transformation passes."
        ),
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the input model file (e.g., openvino_model.xml).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path for the generated SVG file (e.g., graph.svg).",
    )
    parser.add_argument(
        "--passes",
        action="append",
        default=None,
        help=(
            "Ordered comma-separated list of transformation passes to apply. "
            f"Available: {', '.join(list_registered_passes())}. "
            "Omit to render the raw graph without passes."
        ),
    )
    parser.add_argument(
        "--pass-option",
        action="append",
        default=None,
        metavar="PASS.OPTION=VALUE",
        help=(
            "Repeatable option for one pass, passed to that pass's constructor. "
            "Examples: 'hide-constants.skip_consumer_op_types=Result', "
            "'highlight.border_width=4', 'hide-constants.enabled=false'. "
            "Values are parsed as JSON when possible, else as a comma list or plain text."
        ),
    )
    parser.add_argument(
        "--highlight",
        action="append",
        default=None,
        help=(
            "Comma-separated (or repeated) node names to highlight in red. "
            "Shortcut for '--pass-option highlight.node_names=...'."
        ),
    )
    parser.add_argument(
        "--highlight-exact",
        action="append",
        default=None,
        help=(
            "Repeatable exact node name to highlight without comma splitting or "
            "whitespace stripping (useful for names containing commas or spaces)."
        ),
    )
    parser.add_argument(
        "--highlight-color",
        default=None,
        help="Border color for highlighted nodes (default: red). Shortcut for highlight.border_color.",
    )
    parser.add_argument(
        "--hide-edge-tensors",
        action="store_true",
        help="Omit tensor shape/dtype labels on edges (can make huge graphs cleaner).",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print node/edge counts and timing breakdown for each pipeline stage.",
    )
    return parser


def _build_passes_from_args(args: argparse.Namespace) -> list[TransformationPass]:
    """Create the pass objects named in --passes, in the order given.

    Every pass is built the same way, build_pass(name, **options), so a newly
    registered pass can be configured from the CLI without editing this file.
    """
    pass_names = [name.lower() for name in _parse_csv_values(args.passes)]
    options = _parse_pass_options(args.pass_option)

    # --highlight, --highlight-exact and --highlight-color are shortcuts for highlight.* options.
    highlight_names = _parse_csv_values(args.highlight) + list(args.highlight_exact or ())
    if highlight_names:
        options.setdefault("highlight", {})["node_names"] = highlight_names
    if args.highlight_color is not None:
        options.setdefault("highlight", {})["border_color"] = args.highlight_color

    # Options for a pass that will not run are almost certainly a user mistake.
    for name in options:
        if name not in pass_names:
            raise PassConfigurationError(
                f"Options were given for pass '{name}', but it is not in --passes. "
                f"Add it to your --passes list (e.g., '--passes {name}')."
            )

    return [build_pass(name, **options.get(name, {})) for name in pass_names]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns the exit code: 0 on success, 1 on a handled error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        selected_passes = _build_passes_from_args(args)
        renderer = GraphvizRenderer(show_edge_tensors=not args.hide_edge_tensors)
        result = visualize_model(
            args.model,
            args.output,
            passes=selected_passes,
            renderer=renderer,
        )
    except VisualizerError as exc:
        # Our own errors get a one-line message. Real bugs still show a traceback.
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved SVG to: {result.output_path}")
    if args.profile:
        print(
            f"Graph size : {result.initial_nodes} nodes, {result.initial_edges} edges "
            f"-> {result.final_nodes} nodes, {result.final_edges} edges"
        )
        print(
            f"Timings    : load={result.timings.load_seconds:.3f}s, "
            f"passes={result.timings.transform_seconds:.3f}s, "
            f"render={result.timings.render_seconds:.3f}s, "
            f"total={result.timings.total_seconds:.3f}s"
        )
    return 0
