"""Transformation passes: steps that tidy up the graph before it is drawn.

Each pass edits the graph in place and returns it. The graph is already a copy
made by the parser, so editing it never touches the original model, and skipping
a deep copy per pass saves time and memory on large models.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any

from .exceptions import PassConfigurationError
from .graph import ComputeGraph, Edge, Node, TensorInfo, TensorShape, normalize_dtype


def _as_str_tuple(values: str | Iterable[str]) -> tuple[str, ...]:
    """Accept one string or many and always return a tuple of strings.

    Without this, frozenset("Result") would become {'R', 'e', 's', ...}.
    """
    if isinstance(values, str):
        return (values,)
    return tuple(values)


class TransformationPass(ABC):
    """Base class for passes. Subclasses implement apply()."""

    # The name used on the command line, e.g. --passes hide-constants.
    pass_name: str = "base"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    @abstractmethod
    def apply(self, graph: ComputeGraph) -> ComputeGraph:
        """Change the graph and return it."""


class TransformationPipeline:
    """An ordered list of passes, run one after another."""

    def __init__(self, passes: Sequence[TransformationPass] | None = None) -> None:
        self._passes: list[TransformationPass] = list(passes) if passes else []

    @property
    def passes(self) -> tuple[TransformationPass, ...]:
        return tuple(self._passes)

    def add_pass(self, transformation_pass: TransformationPass) -> TransformationPipeline:
        """Append a pass. Returns the pipeline so calls can be chained."""
        self._passes.append(transformation_pass)
        return self

    def run(self, graph: ComputeGraph) -> ComputeGraph:
        """Run each enabled pass in order. Disabled passes are skipped."""
        current = graph
        for transformation_pass in self._passes:
            if transformation_pass.enabled:
                current = transformation_pass.apply(current)
        return current


class NodeHighlightingPass(TransformationPass):
    """Give the nodes with the given names a colored border (red by default)."""

    pass_name = "highlight"

    def __init__(
        self,
        node_names: Iterable[str],
        *,
        border_color: str = "red",
        border_width: float = 2.5,
        enabled: bool = True,
    ) -> None:
        super().__init__(enabled=enabled)
        self.node_names: list[str] = list(_as_str_tuple(node_names))
        if not self.node_names:
            raise PassConfigurationError(
                "The 'highlight' pass needs at least one node name "
                "(CLI: --highlight / --highlight-exact; API: NodeHighlightingPass([...]))."
            )
        # Check here, where the option is known, so a bad value fails with a clear
        # message instead of a TypeError later inside the renderer.
        # (bool is a subclass of int, so 'true' from the CLI is rejected explicitly.)
        if isinstance(border_width, bool) or not isinstance(border_width, (int, float)) or border_width <= 0:
            raise PassConfigurationError(
                f"The 'highlight' option 'border_width' must be a positive number, got {border_width!r}."
            )
        self.border_color = border_color
        self.border_width = border_width

    def apply(self, graph: ComputeGraph) -> ComputeGraph:
        # Look each name up in the name index instead of checking every node.
        seen_ids: set[int] = set()
        for name in self.node_names:
            for node in graph.get_nodes_by_name(name):
                if node.node_id in seen_ids:
                    continue
                seen_ids.add(node.node_id)
                # Only styling changes. The node's real attributes are untouched.
                node.visual.border_color = self.border_color
                node.visual.border_width = self.border_width
        return graph


def _resolve_constant_dtype(const_node: Node, edge: Edge) -> str | None:
    """Find a Constant's dtype: from the edge first, then the node's port, then its attributes."""
    if edge.tensor is not None and edge.tensor.dtype:
        return edge.tensor.dtype
    if edge.src_port in const_node.output_tensors:
        port_dtype = const_node.output_tensors[edge.src_port].dtype
        if port_dtype:
            return port_dtype
    raw_dtype = const_node.attributes.get("dtype")
    return normalize_dtype(str(raw_dtype)) if raw_dtype is not None else None


def _resolve_constant_descriptor(const_node: Node, edge: Edge) -> str:
    """Build the label for a hidden Constant, e.g. 'fp32[1024, 768]'.

    Checks the same three places as _resolve_constant_dtype for the shape.
    """
    dtype = _resolve_constant_dtype(const_node, edge)
    shape: TensorShape | None = edge.tensor.shape if edge.tensor is not None else None

    if shape is None and edge.src_port in const_node.output_tensors:
        shape = const_node.output_tensors[edge.src_port].shape

    if shape is None and "shape" in const_node.attributes:
        raw_shape = const_node.attributes["shape"]
        if isinstance(raw_shape, TensorShape):
            shape = raw_shape
        elif isinstance(raw_shape, str):
            return f"{dtype}{raw_shape}" if dtype else raw_shape
        elif isinstance(raw_shape, Iterable):
            shape = TensorShape.from_iterable(raw_shape)

    formatted = TensorInfo(dtype=dtype, shape=shape).format()
    return formatted if formatted else "unknown"


class ConstantHidingPass(TransformationPass):
    """Hide Constant nodes and write their dtype and shape onto the nodes that use them.

    A MatMul whose input 1 was a weight Constant ends up with the attribute
    '[1]: fp32[1024, 768]'. If one Constant feeds several nodes, each label
    gets '(shared: <constant id>)' so you can still see they share weights.
    """

    pass_name = "hide-constants"

    def __init__(
        self,
        *,
        constant_op_types: Iterable[str] = ("Constant",),
        skip_consumer_op_types: Iterable[str] = (),
        enabled: bool = True,
    ) -> None:
        super().__init__(enabled=enabled)
        self.constant_op_types: frozenset[str] = frozenset(_as_str_tuple(constant_op_types))
        # Constants feeding these op types keep their visible edge.
        self.skip_consumer_op_types: frozenset[str] = frozenset(
            _as_str_tuple(skip_consumer_op_types)
        )

    def apply(self, graph: ComputeGraph) -> ComputeGraph:
        # Collect the IDs first: we delete nodes inside the loop, and changing a
        # dict while looping over it is an error in Python.
        constant_ids = [
            node.node_id for node in graph.nodes() if node.op_type in self.constant_op_types
        ]

        for const_id in constant_ids:
            if not graph.has_node(const_id):
                continue

            const_node = graph.get_node(const_id)
            out_edges = graph.out_edges(const_id, sorted_order=False)
            if not out_edges:
                continue

            edges_to_hide = [
                edge
                for edge in out_edges
                if graph.get_node(edge.dst_node).op_type not in self.skip_consumer_op_types
            ]
            if not edges_to_hide:
                continue

            # Remember which consumers were already folded, so running this pass a
            # second time still knows the Constant was shared.
            folded_consumers: set[int] = const_node.visual.extra.setdefault(
                "_folded_consumers", set()
            )
            all_consumers = folded_consumers | {edge.dst_node for edge in out_edges}
            is_shared = len(all_consumers) > 1

            for edge in edges_to_hide:
                consumer = graph.get_node(edge.dst_node)
                descriptor = _resolve_constant_descriptor(const_node, edge)
                if is_shared:
                    descriptor = f"{descriptor} (shared: {const_id})"

                # The key is the input port the Constant was plugged into, e.g. '[1]'.
                attr_key = f"[{edge.dst_port}]"
                if attr_key in consumer.attributes:
                    consumer.attributes[attr_key] = f"{consumer.attributes[attr_key]}, {descriptor}"
                else:
                    consumer.attributes[attr_key] = descriptor

                folded_consumers.add(edge.dst_node)
                graph.remove_edge(edge.edge_id)

            # Delete the Constant only when nothing is connected to it any more.
            # If some edges were skipped, it stays visible for those.
            if not graph.in_edges(const_id, sorted_order=False) and not graph.out_edges(
                const_id, sorted_order=False
            ):
                graph.remove_node(const_id)

        return graph


class WeightDecompressionFoldingPass(TransformationPass):
    """Remove the Convert step that sits right after a stored weight.

    Models saved in fp16 store weights as 'Constant (fp16) -> Convert (to fp32) -> MatMul'.
    This pass turns that into 'Constant -> MatMul' with the edge labeled 'fp16->fp32[shape]'.
    A Convert fed by anything other than a Constant is left alone.
    Run it before hide-constants, so the Constant connects straight to its user.
    """

    pass_name = "fold-weight-converts"

    def __init__(
        self,
        *,
        constant_op_types: Iterable[str] = ("Constant",),
        convert_op_types: Iterable[str] = ("Convert",),
        enabled: bool = True,
    ) -> None:
        super().__init__(enabled=enabled)
        self.constant_op_types: frozenset[str] = frozenset(_as_str_tuple(constant_op_types))
        self.convert_op_types: frozenset[str] = frozenset(_as_str_tuple(convert_op_types))

    def apply(self, graph: ComputeGraph) -> ComputeGraph:
        # Collect IDs first, since nodes are deleted inside the loop.
        convert_ids = [
            node.node_id for node in graph.nodes() if node.op_type in self.convert_op_types
        ]

        for conv_id in convert_ids:
            if not graph.has_node(conv_id):
                continue

            in_edges = graph.in_edges(conv_id, sorted_order=False)
            out_edges = graph.out_edges(conv_id, sorted_order=False)

            # Only a Convert with exactly one input, coming from a Constant, and
            # at least one user.
            if len(in_edges) != 1 or not out_edges:
                continue

            in_edge = in_edges[0]
            const_node = graph.get_node(in_edge.src_node)
            if const_node.op_type not in self.constant_op_types:
                continue

            conv_node = graph.get_node(conv_id)

            # The type before the Convert (from the Constant) and after it.
            src_dtype = _resolve_constant_dtype(const_node, in_edge)

            raw_dest = conv_node.attributes.get("destination_type")
            conv_dest_dtype = normalize_dtype(str(raw_dest)) if raw_dest is not None else None

            # Connect the Constant straight to each of the Convert's users.
            for out_edge in out_edges:
                dst_dtype = (
                    out_edge.tensor.dtype
                    if (out_edge.tensor is not None and out_edge.tensor.dtype)
                    else conv_dest_dtype
                )
                if src_dtype and dst_dtype and src_dtype != dst_dtype:
                    combined_dtype: str | None = f"{src_dtype}->{dst_dtype}"
                else:
                    combined_dtype = dst_dtype or src_dtype

                shape = (
                    out_edge.tensor.shape
                    if (out_edge.tensor is not None and out_edge.tensor.shape is not None)
                    else (in_edge.tensor.shape if in_edge.tensor is not None else None)
                )
                graph.add_edge(
                    src_node=const_node.node_id,
                    src_port=in_edge.src_port,
                    dst_node=out_edge.dst_node,
                    dst_port=out_edge.dst_port,
                    tensor=TensorInfo(dtype=combined_dtype, shape=shape),
                )

            # The Convert is now bypassed. Delete it together with its old edges.
            graph.remove_node(conv_id, remove_incident_edges=True)

        return graph


# Pass name -> pass class, so the CLI can build any pass from its name
# without a special case for each one.
_PASS_REGISTRY: dict[str, type[TransformationPass]] = {
    NodeHighlightingPass.pass_name: NodeHighlightingPass,
    ConstantHidingPass.pass_name: ConstantHidingPass,
    WeightDecompressionFoldingPass.pass_name: WeightDecompressionFoldingPass,
}


def register_pass(pass_cls: type[TransformationPass], name: str | None = None) -> None:
    """Add a custom pass so it can be used by name, including from the CLI."""
    key = (name or pass_cls.pass_name).strip().lower()
    _PASS_REGISTRY[key] = pass_cls


def list_registered_passes() -> list[str]:
    return sorted(_PASS_REGISTRY)


def build_pass(pass_name: str, **kwargs: Any) -> TransformationPass:
    """Create a pass from its name and options, e.g. build_pass('highlight', node_names=['x'])."""
    key = pass_name.strip().lower()
    pass_cls = _PASS_REGISTRY.get(key)
    if pass_cls is None:
        available = ", ".join(list_registered_passes())
        raise PassConfigurationError(
            f"Unknown transformation pass '{pass_name}'. Available passes: {available}."
        )
    try:
        return pass_cls(**kwargs)
    except TypeError as exc:
        # A wrong option name raises TypeError. Show which options do exist.
        accepted = ", ".join(inspect.signature(pass_cls).parameters)
        raise PassConfigurationError(
            f"Invalid options for pass '{pass_name}': {exc}. Accepted options: {accepted}."
        ) from exc
