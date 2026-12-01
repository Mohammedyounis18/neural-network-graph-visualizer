"""The main entry point for Python users: visualize_model() runs the whole pipeline."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .graph import ComputeGraph
from .parsers import load_model
from .passes import TransformationPass, TransformationPipeline
from .renderer import GraphvizRenderer


@dataclass(frozen=True)
class StageTimings:
    """How many seconds each stage took."""

    load_seconds: float
    transform_seconds: float
    render_seconds: float

    @property
    def total_seconds(self) -> float:
        return self.load_seconds + self.transform_seconds + self.render_seconds


@dataclass(frozen=True)
class VisualizationResult:
    """What visualize_model() returns: the SVG path, the final graph, sizes and timings."""

    output_path: Path
    graph: ComputeGraph
    initial_nodes: int
    initial_edges: int
    final_nodes: int
    final_edges: int
    timings: StageTimings


def visualize_model(
    model_source: str | Path | Any,
    output_path: str | Path,
    *,
    passes: Sequence[TransformationPass] | None = None,
    renderer: GraphvizRenderer | None = None,
) -> VisualizationResult:
    """Load a model, run the passes in order, and draw the result to an SVG file."""
    # perf_counter() is a high-resolution clock meant for timing code.
    t0 = time.perf_counter()
    # 1. Load: model file -> ComputeGraph.
    graph = load_model(model_source)
    t1 = time.perf_counter()

    # Remember the size before the passes, to report how much they removed.
    initial_nodes = graph.num_nodes
    initial_edges = graph.num_edges

    # 2. Transform: run each pass on the graph.
    pipeline = TransformationPipeline(passes)
    graph = pipeline.run(graph)
    t2 = time.perf_counter()

    # 3. Render: ComputeGraph -> SVG file.
    active_renderer = renderer if renderer is not None else GraphvizRenderer()
    svg_path = active_renderer.render_svg(graph, output_path)
    t3 = time.perf_counter()

    return VisualizationResult(
        output_path=svg_path,
        graph=graph,
        initial_nodes=initial_nodes,
        initial_edges=initial_edges,
        final_nodes=graph.num_nodes,
        final_edges=graph.num_edges,
        timings=StageTimings(
            load_seconds=t1 - t0,
            transform_seconds=t2 - t1,
            render_seconds=t3 - t2,
        ),
    )
