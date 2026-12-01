"""Synthetic ~5,000-node scalability benchmark (assignment Section 5).

Builds a ComputeGraph directly (no OpenVINO needed) shaped like a deep residual
network with fp16 weight decompression, the same pattern seen in TinyLlama:

    prev ──────────────────────────────┐
      │                                ▼
      └──▶ MatMul ◀── Convert ◀── Constant(fp16)
              │                        │
              └────────────▶ Add ◀─────┘ (residual: Add(prev, MatMul))

Each block adds 4 nodes and 5 edges; 1,250 blocks + Parameter + Result = 5,002 nodes.
It then times the passes and the SVG render on that graph.

    python benchmark_synthetic.py                # default 1,250 blocks
    python benchmark_synthetic.py --blocks 2500  # ~10,000 nodes
    python benchmark_synthetic.py --render-raw   # also render the unsimplified graph (slow)
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from model_graph_viewer import (
    ComputeGraph,
    ConstantHidingPass,
    GraphvizRenderer,
    NodeHighlightingPass,
    TensorInfo,
    TensorShape,
    TransformationPipeline,
    WeightDecompressionFoldingPass,
)

HIDDEN = 768


def build_residual_graph(num_blocks: int) -> ComputeGraph:
    """Build a chain of 'fp16 weight -> Convert -> MatMul -> residual Add' blocks."""
    g = ComputeGraph(f"synthetic_residual_{num_blocks}")
    act = TensorInfo("fp32", TensorShape(("?", HIDDEN)))
    weight_fp16 = TensorInfo("fp16", TensorShape((HIDDEN, HIDDEN)))
    weight_fp32 = TensorInfo("fp32", TensorShape((HIDDEN, HIDDEN)))

    prev = g.add_node("input", "Parameter", output_tensors={0: act}).node_id
    for i in range(num_blocks):
        const = g.add_node(f"w_{i}", "Constant", attributes={"dtype": "fp16"}).node_id
        conv = g.add_node(f"w_{i}_decompress", "Convert", attributes={"destination_type": "f32"})
        matmul = g.add_node(f"mm_{i}", "MatMul").node_id
        add = g.add_node(f"residual_{i}", "Add").node_id

        g.add_edge(const, 0, conv.node_id, 0, weight_fp16)
        g.add_edge(conv.node_id, 0, matmul, 1, weight_fp32)
        g.add_edge(prev, 0, matmul, 0, act)
        g.add_edge(prev, 0, add, 0, act)  # skip connection branches around the MatMul
        g.add_edge(matmul, 0, add, 1, act)
        prev = add

    result = g.add_node("output", "Result").node_id
    g.add_edge(prev, 0, result, 0, act)
    return g


def main(argv: list[str] | None = None) -> int:
    """Build the graph, run the passes, render to a temp folder, and print sizes and timings."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blocks", type=int, default=1250, help="Residual blocks (4 nodes each).")
    parser.add_argument("--render-raw", action="store_true", help="Also render the raw graph.")
    args = parser.parse_args(argv)

    out_dir = Path(tempfile.mkdtemp(prefix="mgv_bench_"))
    renderer = GraphvizRenderer(show_edge_tensors=False)

    t0 = time.perf_counter()
    graph = build_residual_graph(args.blocks)
    t1 = time.perf_counter()
    nodes_before, edges_before = graph.num_nodes, graph.num_edges

    if args.render_raw:
        raw_start = time.perf_counter()
        raw_svg = renderer.render_svg(graph, out_dir / "raw.svg")
        raw_seconds = time.perf_counter() - raw_start
        print(f"Raw render : {raw_seconds:.3f}s ({raw_svg.stat().st_size / 1e6:.1f} MB)")

    t2 = time.perf_counter()
    TransformationPipeline(
        [WeightDecompressionFoldingPass(), ConstantHidingPass(), NodeHighlightingPass(["mm_0"])]
    ).run(graph)
    t3 = time.perf_counter()
    graph.validate()
    svg = renderer.render_svg(graph, out_dir / "simplified.svg")
    t4 = time.perf_counter()

    print(f"Graph size : {nodes_before} nodes, {edges_before} edges "
          f"-> {graph.num_nodes} nodes, {graph.num_edges} edges")  # fmt: skip
    print(f"Timings    : build={t1 - t0:.3f}s, passes={t3 - t2:.3f}s, render={t4 - t3:.3f}s")
    print(f"Output     : {svg} ({svg.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
