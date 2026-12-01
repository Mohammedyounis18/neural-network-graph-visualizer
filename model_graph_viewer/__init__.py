"""Draw neural network models as SVG diagrams, with optional clean-up passes.

The data moves through the files in this order:
    parsers.py   reads the model file into a ComputeGraph
    graph.py     defines ComputeGraph (nodes and edges)
    passes.py    tidies the graph, e.g. hides weight Constants
    renderer.py  draws the graph as an SVG with Graphviz
    api.py       visualize_model() runs the three stages in order
    cli.py       the command line, which calls visualize_model()
    exceptions.py  the error types
"""

from .api import StageTimings, VisualizationResult, visualize_model
from .cli import build_arg_parser, main
from .exceptions import (
    GraphIntegrityError,
    ModelLoadError,
    PassConfigurationError,
    RenderError,
    VisualizerError,
)
from .graph import (
    ComputeGraph,
    Edge,
    Node,
    TensorInfo,
    TensorShape,
    VisualMetadata,
    normalize_dtype,
)
from .parsers import ModelParser, OpenVINOParser, load_model, register_parser
from .passes import (
    ConstantHidingPass,
    NodeHighlightingPass,
    TransformationPass,
    TransformationPipeline,
    WeightDecompressionFoldingPass,
    build_pass,
    list_registered_passes,
    register_pass,
)
from .renderer import DEFAULT_NODE_FILLCOLOR, NODE_FILLCOLOR_BY_TYPE, GraphvizRenderer

__all__ = [
    # Exceptions
    "VisualizerError",
    "ModelLoadError",
    "GraphIntegrityError",
    "PassConfigurationError",
    "RenderError",
    # Graph IR
    "TensorShape",
    "TensorInfo",
    "VisualMetadata",
    "Node",
    "Edge",
    "ComputeGraph",
    "normalize_dtype",
    # Parsers
    "ModelParser",
    "OpenVINOParser",
    "register_parser",
    "load_model",
    # Passes
    "TransformationPass",
    "TransformationPipeline",
    "NodeHighlightingPass",
    "ConstantHidingPass",
    "WeightDecompressionFoldingPass",
    "register_pass",
    "list_registered_passes",
    "build_pass",
    # Renderer
    "DEFAULT_NODE_FILLCOLOR",
    "NODE_FILLCOLOR_BY_TYPE",
    "GraphvizRenderer",
    # High-level API & CLI
    "StageTimings",
    "VisualizationResult",
    "visualize_model",
    "build_arg_parser",
    "main",
]
