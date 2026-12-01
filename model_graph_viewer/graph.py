"""The graph data structure that every other stage works on.

A model is stored here as boxes (nodes) and arrows (edges). Nothing in this file
knows about OpenVINO or Graphviz, so a parser for another format can build the
same graph and the passes and renderer keep working unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from .exceptions import GraphIntegrityError

# OpenVINO's short type names mapped to the names people usually write.
# Anything not listed (e.g. 'bf16') is shown as-is.
_DTYPE_DISPLAY_MAP: dict[str, str] = {
    "f16": "fp16",
    "f32": "fp32",
    "f64": "fp64",
    "i4": "int4",
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "u1": "uint1",
    "u4": "uint4",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
    "u64": "uint64",
    "boolean": "bool",
}


def normalize_dtype(raw_dtype: str | None) -> str | None:
    """Turn a raw type name like 'f32' into its display name 'fp32'."""
    if not raw_dtype:
        return None
    key = raw_dtype.strip().lower()
    return _DTYPE_DISPLAY_MAP.get(key, raw_dtype)


@dataclass(frozen=True)
class TensorShape:
    """The size of a tensor in each dimension, e.g. (1, 768).

    A dimension can be a number, '?' (only known at run time), or a range like
    '1..128'. dims=None means even the number of dimensions is unknown.
    """

    dims: tuple[int | str, ...] | None = None

    def __post_init__(self) -> None:
        if self.dims is None:
            return
        normalized: list[int | str] = []
        for dim in self.dims:
            # bool is a subclass of int in Python, so rule it out explicitly.
            if isinstance(dim, int) and not isinstance(dim, bool):
                # OpenVINO writes an unknown size as -1. We show it as '?'.
                normalized.append("?" if dim < 0 else dim)
            else:
                normalized.append(str(dim))
        # The dataclass is frozen, so normal assignment is blocked. This is the
        # standard way to set a field once during construction.
        object.__setattr__(self, "dims", tuple(normalized))

    @classmethod
    def from_iterable(cls, dims: Iterable[int | str] | None) -> TensorShape:
        """Build a shape from any sequence, e.g. a list."""
        if dims is None:
            return cls(None)
        return cls(tuple(dims))

    @property
    def is_dynamic(self) -> bool:
        """True if any part of the shape is not a fixed number."""
        if self.dims is None:
            return True
        return any(not isinstance(d, int) for d in self.dims)

    def format(self) -> str:
        """Text for the diagram: '[1, 768]', '[?, 768]' or '[...]'."""
        if self.dims is None:
            return "[...]"
        return "[" + ", ".join(str(d) for d in self.dims) + "]"

    def __str__(self) -> str:
        return self.format()


@dataclass(frozen=True)
class TensorInfo:
    """What flows along an edge: its number type and shape, e.g. fp32[1024, 768].

    Only the description is stored, never the actual numbers.
    """

    dtype: str | None = None
    shape: TensorShape | None = None

    def format(self) -> str:
        """Join dtype and shape into 'fp32[1024, 768]', or show whichever exists."""
        dtype_part = self.dtype or ""
        shape_part = self.shape.format() if self.shape is not None else ""
        if dtype_part and shape_part:
            return f"{dtype_part}{shape_part}"
        return dtype_part or shape_part

    def __str__(self) -> str:
        return self.format()


@dataclass
class VisualMetadata:
    """Styling for a node, such as a highlight border.

    Kept apart from the op's real attributes so styling never shows up as
    model data in the diagram.
    """

    border_color: str | None = None
    fill_color: str | None = None
    border_width: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Node:
    """One operation in the model, such as MatMul, Add or Constant."""

    # Fixed attribute list: no per-object __dict__, which saves memory on
    # graphs with thousands of nodes and turns attribute typos into errors.
    __slots__ = ("_node_id", "_name", "op_type", "attributes", "visual", "output_tensors")

    def __init__(
        self,
        node_id: int,
        name: str,
        op_type: str,
        attributes: dict[str, Any] | None = None,
        visual: VisualMetadata | None = None,
        output_tensors: dict[int, TensorInfo] | None = None,
    ) -> None:
        self._node_id = node_id
        self._name = name
        self.op_type = op_type
        self.attributes: dict[str, Any] = dict(attributes) if attributes else {}
        self.visual: VisualMetadata = visual if visual is not None else VisualMetadata()
        # Output port number -> what that port produces. Kept on the node so we
        # still know about an output even when nothing is connected to it.
        self.output_tensors: dict[int, TensorInfo] = dict(output_tensors) if output_tensors else {}

    # node_id and name are read-only because the graph indexes nodes by them.
    # Changing them directly would leave those indexes out of date, so renaming
    # goes through ComputeGraph.rename_node() instead.
    @property
    def node_id(self) -> int:
        return self._node_id

    @property
    def name(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return f"Node(node_id={self._node_id}, name={self._name!r}, op_type={self.op_type!r})"


@dataclass(frozen=True)
class Edge:
    """An arrow from an output port of one node to an input port of another.

    Frozen so an edge cannot be re-pointed behind the graph's back. To rewire,
    remove the edge and add a new one.
    """

    edge_id: int
    src_node: int
    src_port: int
    dst_node: int
    dst_port: int
    tensor: TensorInfo | None = None


class ComputeGraph:
    """Holds all nodes and edges, plus lookup tables for fast access."""

    def __init__(self, name: str = "model") -> None:
        self.name = name
        self._nodes: dict[int, Node] = {}
        self._edges: dict[int, Edge] = {}
        # For each node, the IDs of the edges leaving it and entering it.
        # This makes "what is connected to this node?" instant instead of a
        # scan over every edge in the graph.
        self._out_edges: dict[int, set[int]] = {}
        self._in_edges: dict[int, set[int]] = {}
        # Name -> node IDs. A set, because two nodes can share a name.
        self._nodes_by_name: dict[str, set[int]] = {}
        # IDs are handed out in order and never reused.
        self._next_node_id: int = 0
        self._next_edge_id: int = 0

    # --- Counts & membership -------------------------------------------------

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_edges(self) -> int:
        return len(self._edges)

    def has_node(self, node_id: int) -> bool:
        return node_id in self._nodes

    def has_edge(self, edge_id: int) -> bool:
        return edge_id in self._edges

    # --- Node operations -----------------------------------------------------

    def add_node(
        self,
        name: str,
        op_type: str,
        attributes: dict[str, Any] | None = None,
        visual: VisualMetadata | None = None,
        output_tensors: dict[int, TensorInfo] | None = None,
        node_id: int | None = None,
    ) -> Node:
        """Create a node, register it in every lookup table, and return it."""
        if node_id is None:
            node_id = self._next_node_id
            self._next_node_id += 1
        else:
            if node_id in self._nodes:
                raise GraphIntegrityError(f"Duplicate node_id: {node_id}")
            # Keep the counter ahead of any ID chosen by hand.
            if node_id >= self._next_node_id:
                self._next_node_id = node_id + 1

        node = Node(
            node_id=node_id,
            name=name,
            op_type=op_type,
            attributes=attributes,
            visual=visual,
            output_tensors=output_tensors,
        )
        self._nodes[node_id] = node
        self._out_edges[node_id] = set()
        self._in_edges[node_id] = set()
        self._nodes_by_name.setdefault(name, set()).add(node_id)
        return node

    def rename_node(self, node_id: int, new_name: str) -> None:
        """Change a node's name and move it to the right entry in the name index."""
        node = self.get_node(node_id)
        old_name = node._name
        if old_name == new_name:
            return

        old_bucket = self._nodes_by_name.get(old_name)
        if old_bucket is not None:
            old_bucket.discard(node_id)
            if not old_bucket:
                del self._nodes_by_name[old_name]

        node._name = new_name
        self._nodes_by_name.setdefault(new_name, set()).add(node_id)

    def get_node(self, node_id: int) -> Node:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise GraphIntegrityError(f"Node ID {node_id} does not exist.") from exc

    def get_nodes_by_name(self, name: str) -> list[Node]:
        """All nodes with this name, ordered by ID."""
        ids = self._nodes_by_name.get(name, ())
        return [self._nodes[nid] for nid in sorted(ids)]

    def nodes(self) -> Iterator[Node]:
        return iter(self._nodes.values())

    def remove_node(self, node_id: int, *, remove_incident_edges: bool = False) -> None:
        """Delete a node.

        Refuses if edges are still attached, since they would point at nothing.
        Pass remove_incident_edges=True to delete those edges as well.
        """
        node = self.get_node(node_id)
        incident_in = list(self._in_edges[node_id])
        incident_out = list(self._out_edges[node_id])

        if (incident_in or incident_out) and not remove_incident_edges:
            raise GraphIntegrityError(
                f"Cannot remove node {node_id} ({node.name!r}): it still has "
                f"{len(incident_in)} incoming and {len(incident_out)} outgoing edge(s)."
            )

        for eid in incident_in:
            self.remove_edge(eid)
        for eid in incident_out:
            # An edge from the node to itself was already removed in the loop above.
            if eid in self._edges:
                self.remove_edge(eid)

        del self._nodes[node_id]
        del self._in_edges[node_id]
        del self._out_edges[node_id]

        name_set = self._nodes_by_name.get(node.name)
        if name_set is not None:
            name_set.discard(node_id)
            if not name_set:
                del self._nodes_by_name[node.name]

    # --- Edge operations -----------------------------------------------------

    def add_edge(
        self,
        src_node: int,
        src_port: int,
        dst_node: int,
        dst_port: int,
        tensor: TensorInfo | None = None,
    ) -> Edge:
        """Connect src_node's output port to dst_node's input port and return the edge."""
        if src_node not in self._nodes:
            raise GraphIntegrityError(f"Source node {src_node} does not exist.")
        if dst_node not in self._nodes:
            raise GraphIntegrityError(f"Destination node {dst_node} does not exist.")
        if src_port < 0 or dst_port < 0:
            raise GraphIntegrityError(
                f"Port indices must be non-negative (got src_port={src_port}, dst_port={dst_port})."
            )

        edge_id = self._next_edge_id
        self._next_edge_id += 1
        edge = Edge(
            edge_id=edge_id,
            src_node=src_node,
            src_port=src_port,
            dst_node=dst_node,
            dst_port=dst_port,
            tensor=tensor,
        )
        # Record the edge in all three places that need to know about it.
        self._edges[edge_id] = edge
        self._out_edges[src_node].add(edge_id)
        self._in_edges[dst_node].add(edge_id)
        return edge

    def get_edge(self, edge_id: int) -> Edge:
        try:
            return self._edges[edge_id]
        except KeyError as exc:
            raise GraphIntegrityError(f"Edge ID {edge_id} does not exist.") from exc

    def edges(self) -> Iterator[Edge]:
        return iter(self._edges.values())

    def in_edges(self, node_id: int, *, sorted_order: bool = True) -> list[Edge]:
        """Edges coming into a node, by input port. sorted_order=False skips the sort."""
        if node_id not in self._nodes:
            raise GraphIntegrityError(f"Node ID {node_id} does not exist.")
        edges = [self._edges[eid] for eid in self._in_edges[node_id]]
        if sorted_order:
            edges.sort(key=lambda e: (e.dst_port, e.edge_id))
        return edges

    def out_edges(self, node_id: int, *, sorted_order: bool = True) -> list[Edge]:
        """Edges leaving a node, by output port. sorted_order=False skips the sort."""
        if node_id not in self._nodes:
            raise GraphIntegrityError(f"Node ID {node_id} does not exist.")
        edges = [self._edges[eid] for eid in self._out_edges[node_id]]
        if sorted_order:
            edges.sort(key=lambda e: (e.src_port, e.edge_id))
        return edges

    def remove_edge(self, edge_id: int) -> None:
        """Delete an edge from the graph and from both of its nodes' edge sets."""
        edge = self.get_edge(edge_id)
        self._out_edges[edge.src_node].discard(edge_id)
        self._in_edges[edge.dst_node].discard(edge_id)
        del self._edges[edge_id]

    def validate(self) -> None:
        """Check that all lookup tables agree with each other.

        Raises GraphIntegrityError on the first mismatch. Tests call this after
        every pass to prove the pass left the graph in a consistent state.
        """
        # Every edge must point at real nodes and be listed on both of them.
        for eid, edge in self._edges.items():
            if edge.edge_id != eid:
                raise GraphIntegrityError(f"Edge key {eid} mismatches edge_id {edge.edge_id}.")
            if edge.src_node not in self._nodes or edge.dst_node not in self._nodes:
                raise GraphIntegrityError(f"Edge {eid} references missing endpoint.")
            if eid not in self._out_edges[edge.src_node]:
                raise GraphIntegrityError(f"Edge {eid} missing from _out_edges[{edge.src_node}].")
            if eid not in self._in_edges[edge.dst_node]:
                raise GraphIntegrityError(f"Edge {eid} missing from _in_edges[{edge.dst_node}].")

        # Every node must be in the name index, and its edge sets must only
        # contain edges that really start or end at it.
        for nid, node in self._nodes.items():
            if node.node_id != nid:
                raise GraphIntegrityError(f"Node key {nid} mismatches node_id {node.node_id}.")
            if nid not in self._nodes_by_name.get(node.name, set()):
                raise GraphIntegrityError(f"Node {nid} missing from _nodes_by_name index.")
            for eid in self._out_edges[nid]:
                if eid not in self._edges or self._edges[eid].src_node != nid:
                    raise GraphIntegrityError(f"Corrupt _out_edges entry {eid} on node {nid}.")
            for eid in self._in_edges[nid]:
                if eid not in self._edges or self._edges[eid].dst_node != nid:
                    raise GraphIntegrityError(f"Corrupt _in_edges entry {eid} on node {nid}.")

        # The other direction: the name index must not hold deleted or renamed nodes.
        for indexed_name, ids in self._nodes_by_name.items():
            if not ids:
                raise GraphIntegrityError(f"Empty bucket in _nodes_by_name for {indexed_name!r}.")
            for nid in ids:
                if nid not in self._nodes:
                    raise GraphIntegrityError(
                        f"Stale node_id {nid} in _nodes_by_name[{indexed_name!r}]."
                    )
                if self._nodes[nid].name != indexed_name:
                    raise GraphIntegrityError(
                        f"Node {nid} indexed under {indexed_name!r}, actual name is {self._nodes[nid].name!r}."
                    )
