"""Reading a model file and turning it into a ComputeGraph.

This is the only file that talks to OpenVINO. To support another format such as
ONNX, write a ModelParser subclass and register it with register_parser(".onnx", ...).
Nothing else in the package has to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .exceptions import ModelLoadError
from .graph import ComputeGraph, TensorInfo, TensorShape, normalize_dtype


class ModelParser(ABC):
    """Base class for parsers. Each one turns a model into a ComputeGraph."""

    @abstractmethod
    def parse(self, source: Any) -> ComputeGraph:
        """Read the model and return the graph."""


def _extract_ov_tensor_info(ov_output: Any) -> TensorInfo:
    """Read the dtype and shape of one OpenVINO output port.

    Missing information becomes None instead of an error, so one odd op
    cannot stop the whole model from loading.
    """
    dtype: str | None = None
    shape: TensorShape | None = None

    try:
        elem_type = ov_output.get_element_type()
        dtype = normalize_dtype(elem_type.get_type_name())
    except Exception:
        dtype = None

    try:
        pshape = ov_output.get_partial_shape()
        if pshape.rank.is_dynamic:
            # Not even the number of dimensions is known.
            shape = TensorShape(None)
        else:
            dims: list[int | str] = []
            for dim in pshape:
                if dim.is_static:
                    dims.append(int(dim.get_length()))
                else:
                    # A dynamic dimension may still have bounds. OpenVINO uses -1
                    # for "no upper limit".
                    min_len = dim.get_min_length()
                    max_len = dim.get_max_length()
                    if min_len <= 0 and max_len < 0:
                        dims.append("?")
                    elif max_len < 0:
                        dims.append(f"{min_len}..")
                    else:
                        dims.append(f"{min_len}..{max_len}")
            shape = TensorShape(tuple(dims))
    except Exception:
        shape = None

    return TensorInfo(dtype=dtype, shape=shape)


def _extract_ov_subgraphs_summary(op: Any) -> str | None:
    """Summarize the inner graphs of If / Loop / TensorIterator ops.

    These ops contain whole smaller graphs. We do not draw them, but we note
    how many ops each one has, e.g. '2 unexpanded (then: 5 ops, else: 3 ops)'.
    """
    bodies: list[tuple[str, int]] = []

    if hasattr(op, "get_then_body") and hasattr(op, "get_else_body"):
        for branch_name, getter in (("then", op.get_then_body), ("else", op.get_else_body)):
            try:
                body = getter()
                if body is not None:
                    bodies.append((branch_name, len(body.get_ordered_ops())))
            except Exception:
                pass
    elif hasattr(op, "get_function"):
        # Some versions take no argument, others take a body index.
        try:
            body = op.get_function()
            if body is not None:
                bodies.append((body.get_friendly_name() or "body", len(body.get_ordered_ops())))
        except TypeError:
            idx = 0
            while True:
                try:
                    body = op.get_function(idx)
                except Exception:
                    break
                if body is None:
                    break
                bodies.append((body.get_friendly_name() or f"body_{idx}", len(body.get_ordered_ops())))
                idx += 1
        except Exception:
            pass

    if not bodies:
        return None
    parts = ", ".join(f"{label}: {count} ops" for label, count in bodies)
    return f"{len(bodies)} unexpanded ({parts})"


# Ops shown by their output's dtype and shape instead of their raw attributes.
#   Constant: its attributes are the weight values themselves, which we never read.
#   Parameter: OpenVINO reports 'element_type: f32, shape: [-1, 16]', which would
#   not match the 'fp32[?, 16]' style used everywhere else.
_DESCRIBED_BY_OUTPUT_OP_TYPES = frozenset({"Constant", "Parameter"})


def _extract_ov_attributes(op: Any, op_type: str) -> dict[str, Any]:
    """Copy an op's settings (e.g. transpose_a, strides) into a plain dict."""
    if op_type in _DESCRIBED_BY_OUTPUT_OP_TYPES:
        return {}

    attrs: dict[str, Any] = {}
    try:
        raw_attrs = op.get_attributes()
    except Exception:
        raw_attrs = {}

    for key, val in raw_attrs.items():
        attrs[key] = list(val) if isinstance(val, tuple) else val

    subgraph_summary = _extract_ov_subgraphs_summary(op)
    if subgraph_summary is not None:
        attrs["subgraphs"] = subgraph_summary

    return attrs


def _validate_model_file(source: str | Path) -> Path:
    """Fail early with a clear message if the path is missing or not a file."""
    path = Path(source)
    if not path.exists():
        raise ModelLoadError(f"Model file not found: {path}")
    if not path.is_file():
        raise ModelLoadError(f"Model path is not a file: {path}")
    return path


class OpenVINOParser(ModelParser):
    """Loads an OpenVINO IR model (.xml + .bin) or an in-memory openvino.Model."""

    def parse(self, source: str | Path | Any) -> ComputeGraph:
        # Imported here so the rest of the package works without OpenVINO installed.
        try:
            import openvino as ov
        except ImportError as exc:
            raise ModelLoadError(
                "The 'openvino' package is not installed. Install it with: pip install openvino"
            ) from exc

        ov_model: Any
        if isinstance(source, (str, Path)):
            xml_path = _validate_model_file(source)
            if xml_path.suffix.lower() != ".xml":
                raise ModelLoadError(
                    f"Unsupported file extension '{xml_path.suffix}' for OpenVINO IR. "
                    "Expected a '.xml' model file."
                )

            core = ov.Core()
            try:
                ov_model = core.read_model(str(xml_path))
            except Exception as exc:
                raise ModelLoadError(f"Failed to load OpenVINO model '{xml_path}': {exc}") from exc
            graph_name = ov_model.get_friendly_name() or xml_path.stem
        elif isinstance(source, ov.Model):
            ov_model = source
            graph_name = ov_model.get_friendly_name() or "openvino_model"
        else:
            raise ModelLoadError(
                f"OpenVINOParser expected a path to a .xml file or an openvino.Model, "
                f"got {type(source).__name__}."
            )

        return self._convert_ov_model(ov_model, graph_name)

    def _convert_ov_model(self, ov_model: Any, graph_name: str) -> ComputeGraph:
        """Copy every OpenVINO op into a node, then every connection into an edge.

        This only reads from ov_model, so the original model is never changed.
        """
        graph = ComputeGraph(name=graph_name)
        ops = list(ov_model.get_ordered_ops())
        # OpenVINO's op.get_name() is unique, unlike the friendly name we display.
        # We use it to find which of our node IDs each OpenVINO op became.
        ov_key_to_node_id: dict[str, int] = {}

        # Step 1: create every node. Edges come in step 2, because an edge can
        # only be added once the nodes at both ends exist.
        for op in ops:
            op_key = op.get_name()
            op_type = op.get_type_name()
            friendly_name = op.get_friendly_name() or op_key
            attrs = _extract_ov_attributes(op, op_type)

            output_tensors: dict[int, TensorInfo] = {}
            for out_port in op.outputs():
                output_tensors[int(out_port.get_index())] = _extract_ov_tensor_info(out_port)

            # Constants and Parameters get just a dtype and shape, never weight values.
            if op_type in _DESCRIBED_BY_OUTPUT_OP_TYPES and 0 in output_tensors:
                const_tensor = output_tensors[0]
                if const_tensor.dtype:
                    attrs["dtype"] = const_tensor.dtype
                if const_tensor.shape is not None:
                    attrs["shape"] = const_tensor.shape.format()

            node = graph.add_node(
                name=friendly_name,
                op_type=op_type,
                attributes=attrs,
                output_tensors=output_tensors,
            )
            ov_key_to_node_id[op_key] = node.node_id

        # Step 2: for each output port, add one edge per op that consumes it.
        for op in ops:
            src_id = ov_key_to_node_id[op.get_name()]
            src_node = graph.get_node(src_id)
            for out_port in op.outputs():
                src_port_idx = int(out_port.get_index())
                tensor_info = src_node.output_tensors.get(src_port_idx)
                # get_target_inputs() returns a set, and set order can change
                # between runs. Sorting keeps edge IDs, and therefore the SVG,
                # identical every time.
                targets: list[tuple[int, int]] = []
                for target_input in out_port.get_target_inputs():
                    dst_key = target_input.get_node().get_name()
                    if dst_key in ov_key_to_node_id:
                        targets.append((ov_key_to_node_id[dst_key], int(target_input.get_index())))
                for dst_id, dst_port_idx in sorted(targets):
                    graph.add_edge(
                        src_node=src_id,
                        src_port=src_port_idx,
                        dst_node=dst_id,
                        dst_port=dst_port_idx,
                        tensor=tensor_info,
                    )

        return graph


# File extension -> parser class. load_model() looks the extension up here.
_PARSER_REGISTRY: dict[str, type[ModelParser]] = {
    ".xml": OpenVINOParser,
}


def register_parser(extension: str, parser_cls: type[ModelParser]) -> None:
    """Make load_model() use parser_cls for files with this extension."""
    ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
    _PARSER_REGISTRY[ext] = parser_cls


def load_model(source: str | Path | Any) -> ComputeGraph:
    """Load a model file (picking the parser by extension) or an openvino.Model."""
    if isinstance(source, (str, Path)):
        path = _validate_model_file(source)
        ext = path.suffix.lower()
        parser_cls = _PARSER_REGISTRY.get(ext)
        if parser_cls is None:
            supported = ", ".join(sorted(_PARSER_REGISTRY))
            raise ModelLoadError(
                f"Unsupported model format '{ext}' for '{path.name}'. "
                f"Supported extensions: {supported}."
            )
        return parser_cls().parse(path)

    # Not a path, so assume an openvino.Model object passed from Python.
    return OpenVINOParser().parse(source)
